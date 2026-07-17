"""
config.py
=========
Centralized configuration for the RayCure pipeline.

Design principle: every "magic number" in the pipeline (thresholds, block
sizes, hash parameters) lives here, never inline in logic files. This makes
the pipeline auditable — anyone reviewing a training run can look at one
file and answer "what data went in, and under what rules".
"""

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class DedupConfig:
    """Parameters for the from-scratch MinHash + LSH deduplication engine."""

    # Number of hash functions used to build each document's MinHash signature.
    # Higher = more accurate Jaccard similarity estimate, more compute/memory.
    # 128 is a common production default (used by e.g. CCNet, RefinedWeb).
    num_permutations: int = 128

    # LSH banding: num_permutations must be divisible by num_bands.
    # rows_per_band = num_permutations / num_bands.
    # Lower num_bands -> fewer, larger bands -> stricter matching (fewer false
    # positives, more false negatives). We pick bands/rows to target a
    # similarity threshold of ~0.8 via the standard LSH S-curve approximation:
    #   P(candidate pair) ≈ 1 - (1 - s^rows)^bands
    num_bands: int = 16
    rows_per_band: int = 8  # 16 * 8 = 128 == num_permutations

    # Shingle (n-gram) size in characters used to build the token set that
    # MinHash is computed over. Character shingles (not word shingles) are
    # deliberately used because Hindi (Devanagari) does not always
    # whitespace-tokenize cleanly, and character n-grams are script-agnostic.
    shingle_size: int = 5

    # Documents whose estimated Jaccard similarity is >= this value are
    # considered near-duplicates and one copy is dropped.
    similarity_threshold: float = 0.8

    # 64-bit hashing space. We use a large prime just under 2^61 to keep
    # hash arithmetic inside safe integer range for numpy uint64 ops.
    hash_prime: int = (1 << 61) - 1
    max_hash_value: int = (1 << 32) - 1


@dataclass(frozen=True)
class QualityConfig:
    """Thresholds for heuristic text-quality and script-contamination filters."""

    # Minimum / maximum document length (in characters) to keep.
    # Too short -> likely boilerplate/nav text. Too long -> likely a scrape
    # artifact (concatenated pages, dumped logs, etc.).
    min_doc_chars: int = 200
    max_doc_chars: int = 200_000

    # Minimum ratio of alphabetic characters to total characters. Filters
    # out documents that are mostly punctuation, numbers, or markup debris
    # that survived HTML stripping.
    min_alpha_ratio: float = 0.6

    # For documents tagged as Hindi, the fraction of alphabetic characters
    # that must fall in the Devanagari Unicode block (U+0900–U+097F).
    # This is the core "script contamination" check: it catches documents
    # that were mislabeled as Hindi but are actually English, or are a
    # broken/mixed-encoding scrape.
    min_devanagari_ratio: float = 0.5

    # For documents tagged as English, min fraction of alphabetic chars that
    # must be basic Latin. Symmetric check to catch the reverse mislabeling.
    min_latin_ratio: float = 0.5

    # Max fraction of a document's characters allowed to be a single
    # repeated character run (e.g. "aaaaaaaaa...") — a classic scrape/
    # boilerplate artifact.
    max_repeated_char_ratio: float = 0.2

    # Max fraction of lines in a document that are duplicates of each other
    # (catches repeated nav bars / cookie banners baked into extracted text).
    max_line_duplication_ratio: float = 0.3

    # Minimum mean word length (characters). Extremely low values suggest
    # garbled tokenization or character-soup content.
    min_mean_word_length: float = 2.0
    max_mean_word_length: float = 12.0


@dataclass(frozen=True)
class TokenizationConfig:
    """Parameters for tokenization and sequence packing."""

    # Any HF `tokenizers`-compatible BPE tokenizer file. In production this
    # would point at Sarvam's own multilingual tokenizer; for this reference
    # implementation we train a small BPE tokenizer on the synthetic corpus
    # in main.py so the pipeline is runnable end-to-end with zero external
    # downloads.
    tokenizer_path: str = "artifacts/tokenizer.json"

    vocab_size: int = 8000

    eos_token: str = "<eos>"
    pad_token: str = "<pad>"  # reserved, unused in packing (see pipeline.py)
    unk_token: str = "<unk>"

    # Every packed sequence is exactly this many tokens. No padding is ever
    # emitted — documents are concatenated back-to-back, separated by
    # <eos>, and the final under-full block per shard is either carried
    # over into the next shard (streaming) or dropped, controlled by
    # `drop_last_incomplete_block`.
    block_size: int = 4096

    drop_last_incomplete_block: bool = False


@dataclass(frozen=True)
class PipelineConfig:
    """Ray execution / sharding / I/O parameters."""

    num_ray_workers: int = 4

    # Number of documents each Ray task processes per batch. Small enough
    # to keep per-task memory bounded, large enough to amortize Ray's
    # per-task scheduling overhead.
    docs_per_task: int = 500

    # Number of independent LSH "buckets" partitions used to shard the
    # dedup index across actors (see dedup.py: LSHIndexActor).
    num_lsh_shards: int = 8

    raw_input_dir: str = "data/raw"
    output_dir: str = "data/packed_shards"
    metadata_path: str = "data/packed_shards/metadata.jsonl"

    # Target size (in packed blocks) per output .bin shard. Keeping shards
    # bounded in size means a single shard can be memory-mapped and
    # randomly accessed without loading the whole corpus, and lets the
    # training data loader shuffle at the shard level cheaply.
    blocks_per_shard: int = 2000

    languages: List[str] = field(default_factory=lambda: ["hi", "en"])


DEDUP = DedupConfig()
QUALITY = QualityConfig()
TOKENIZATION = TokenizationConfig()
PIPELINE = PipelineConfig()
