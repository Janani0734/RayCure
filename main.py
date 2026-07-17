"""
main.py
=======
Execution entry point for RayCure.

Generates a synthetic multilingual (Hindi/English) corpus of ~10,000
documents -- including deliberately injected near-duplicates, script-
contaminated documents, and low-quality garbage documents -- trains a
small BPE tokenizer on the fly (so this script has zero external
downloads and runs fully offline/air-gapped), then runs the full
RayCure pipeline end-to-end and prints a summary report.

Run with:
    python main.py

Requires: ray, numpy, tokenizers  (pip install ray numpy tokenizers)
"""

from __future__ import annotations

import logging
import os
import random
import shutil
import sys

import ray

from config import PIPELINE, TOKENIZATION
from pipeline import RawDocument, run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("raycure.main")


# --------------------------------------------------------------------------
# Synthetic corpus generation
# --------------------------------------------------------------------------

_HINDI_SENTENCES = [
    "यह एक अच्छा वाक्य है जो हिंदी में लिखा गया है।",
    "भारत की सांस्कृतिक विविधता पूरी दुनिया में प्रसिद्ध है।",
    "आज मौसम बहुत सुहावना है और हल्की बारिश हो रही है।",
    "शिक्षा किसी भी समाज की उन्नति के लिए अत्यंत आवश्यक है।",
    "तकनीकी विकास ने हमारे जीवन को बहुत आसान बना दिया है।",
    "हिमालय की पर्वत श्रृंखला भारत के उत्तर में स्थित है।",
    "किसान हमारे देश की अर्थव्यवस्था की रीढ़ हैं।",
    "पढ़ाई के साथ-साथ खेलकूद भी उतना ही महत्वपूर्ण है।",
    "भाषा केवल संवाद का माध्यम नहीं बल्कि संस्कृति की पहचान भी है।",
    "समय पर सोना और जागना स्वास्थ्य के लिए लाभदायक होता है।",
]

_ENGLISH_SENTENCES = [
    "The rapid growth of artificial intelligence is reshaping many industries.",
    "Distributed systems require careful handling of failure and consistency.",
    "Renewable energy adoption continues to accelerate around the world.",
    "Reading regularly improves vocabulary and critical thinking skills.",
    "Urban planning must balance infrastructure growth and green spaces.",
    "Open source software has transformed how engineers collaborate globally.",
    "A balanced diet and regular exercise contribute to long-term health.",
    "Startups often iterate quickly based on direct customer feedback.",
    "Historical archives provide valuable context for modern research.",
    "Effective communication is essential for successful teamwork.",
]

_GARBAGE_SNIPPETS = [
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!",
    "123 456 789 000 111 222 333 444 555 666 777 888 999 000 123 456 789",
]


def _make_paragraph(sentences: list[str], rng: random.Random, n_sentences: int) -> str:
    return " ".join(rng.choice(sentences) for _ in range(n_sentences))


def generate_synthetic_corpus(num_docs: int, seed: int = 42) -> list[RawDocument]:
    """
    Builds a synthetic corpus that deliberately mixes:
      - clean Hindi documents (~40%)
      - clean English documents (~40%)
      - near-duplicate documents derived from earlier ones (~10%)
      - script-contaminated documents, e.g. English text tagged as Hindi (~5%)
      - garbage/low-quality documents (~5%)

    This mix exists specifically to prove, at small scale, that every stage
    of the pipeline (quality filter, script filter, dedup) actually fires
    on realistic-looking bad data rather than only ever seeing clean input.
    """
    rng = random.Random(seed)
    docs: list[RawDocument] = []

    n_hindi = int(num_docs * 0.40)
    n_english = int(num_docs * 0.40)
    n_near_dup = int(num_docs * 0.10)
    n_contaminated = int(num_docs * 0.05)
    n_garbage = num_docs - n_hindi - n_english - n_near_dup - n_contaminated

    doc_counter = 0

    for _ in range(n_hindi):
        text = _make_paragraph(_HINDI_SENTENCES, rng, rng.randint(15, 40))
        docs.append(RawDocument(f"doc_{doc_counter:06d}", text, "hi"))
        doc_counter += 1

    for _ in range(n_english):
        text = _make_paragraph(_ENGLISH_SENTENCES, rng, rng.randint(15, 40))
        docs.append(RawDocument(f"doc_{doc_counter:06d}", text, "en"))
        doc_counter += 1

    # Near-duplicates: take an existing clean doc and append/alter slightly.
    base_pool = [d for d in docs]
    for _ in range(n_near_dup):
        base = rng.choice(base_pool)
        suffix_pool = _HINDI_SENTENCES if base.language == "hi" else _ENGLISH_SENTENCES
        near_dup_text = base.text + " " + rng.choice(suffix_pool)
        docs.append(RawDocument(f"doc_{doc_counter:06d}", near_dup_text, base.language))
        doc_counter += 1

    # Script-contaminated: English content mislabeled as Hindi, and vice versa.
    for i in range(n_contaminated):
        if i % 2 == 0:
            text = _make_paragraph(_ENGLISH_SENTENCES, rng, rng.randint(15, 40))
            docs.append(RawDocument(f"doc_{doc_counter:06d}", text, "hi"))
        else:
            text = _make_paragraph(_HINDI_SENTENCES, rng, rng.randint(15, 40))
            docs.append(RawDocument(f"doc_{doc_counter:06d}", text, "en"))
        doc_counter += 1

    # Garbage / low-quality documents.
    for _ in range(n_garbage):
        text = rng.choice(_GARBAGE_SNIPPETS) * rng.randint(1, 3)
        lang = rng.choice(["hi", "en"])
        docs.append(RawDocument(f"doc_{doc_counter:06d}", text, lang))
        doc_counter += 1

    rng.shuffle(docs)
    return docs


# --------------------------------------------------------------------------
# Tokenizer bootstrap (trained locally so the script needs zero downloads)
# --------------------------------------------------------------------------


def train_bpe_tokenizer(corpus_texts: list[str], out_path: str, vocab_size: int) -> None:
    """
    Trains a small byte-level BPE tokenizer on the synthetic corpus using
    the HF `tokenizers` library (the fast Rust-backed tokenizer library --
    NOT the higher-level `datasets`/`transformers` wrappers the assignment
    excludes). In production this would be swapped for Sarvam's actual
    multilingual tokenizer; this local-train path exists purely so
    RayCure is runnable end-to-end offline as a demonstration.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders

    tokenizer = Tokenizer(models.BPE(unk_token=TOKENIZATION.unk_token))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[TOKENIZATION.pad_token, TOKENIZATION.unk_token, TOKENIZATION.eos_token],
    )

    tmp_corpus_path = "artifacts/_tokenizer_train_corpus.txt"
    os.makedirs(os.path.dirname(tmp_corpus_path), exist_ok=True)
    with open(tmp_corpus_path, "w", encoding="utf-8") as f:
        for text in corpus_texts:
            f.write(text.replace("\n", " ") + "\n")

    tokenizer.train([tmp_corpus_path], trainer)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tokenizer.save(out_path)
    logger.info("Trained BPE tokenizer (vocab_size=%d) saved to %s", vocab_size, out_path)


def get_eos_id(tokenizer_path: str) -> int:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(tokenizer_path)
    eos_id = tokenizer.token_to_id(TOKENIZATION.eos_token)
    if eos_id is None:
        raise RuntimeError(f"'{TOKENIZATION.eos_token}' not found in trained tokenizer vocab")
    return eos_id


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def main(num_docs: int = 10_000) -> None:
    # Clean slate for output/artifacts dirs so re-running main.py demonstrates
    # the pipeline deterministically rather than appending to stale output.
    for d in (PIPELINE.output_dir, "artifacts"):
        if os.path.exists(d):
            shutil.rmtree(d)

    logger.info("Generating synthetic corpus of %d documents...", num_docs)
    raw_docs = generate_synthetic_corpus(num_docs)
    logger.info("Generated %d synthetic documents.", len(raw_docs))

    tokenizer_path = TOKENIZATION.tokenizer_path
    logger.info("Training local BPE tokenizer for offline demonstration run...")
    train_bpe_tokenizer(
        [d.text for d in raw_docs], tokenizer_path, TOKENIZATION.vocab_size
    )
    eos_id = get_eos_id(tokenizer_path)
    logger.info("Tokenizer ready. <eos> token id = %d", eos_id)

    logger.info("Initializing Ray...")
    ray.init(
        num_cpus=PIPELINE.num_ray_workers,
        logging_level=logging.WARNING,  # keep Ray's own logs quiet; ours carry the signal
        ignore_reinit_error=True,
    )

    try:
        summary = run_pipeline(raw_docs, tokenizer_path=tokenizer_path, eos_id=eos_id)
    finally:
        ray.shutdown()

    print("\n" + "=" * 72)
    print("RayCure pipeline run complete")
    print("=" * 72)
    for key, value in summary.items():
        print(f"  {key:28s}: {value}")
    print("=" * 72)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    main(num_docs=n)
