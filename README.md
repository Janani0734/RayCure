# RayCure

A from-scratch, Ray-orchestrated distributed data curation pipeline for
turning raw multilingual (Hindi/English) web text into memory-mapped,
sequence-packed binary shards ready for LLM pretraining.

The name reflects what the pipeline does: **Ray** for the distributed
orchestration engine it's built on, **Curate** for the job — cleaning,
deduplicating, and packing raw web text into something a model can
actually train on.

---

## Why this exists

This project is a reference implementation of the kind of pretraining data
infrastructure described in Sarvam AI's *ML Engineer (Data), Foundational
Models* job description: petabyte-scale curation pipelines, from-scratch
deduplication, script-aware quality filtering for Indic languages, and
sequence-packed binary output for efficient training I/O. It's built to be
run, read, and defended end-to-end — every design decision below is one I
can walk through and justify, including the ones I'd change given more
time (see "Known Limitations").

---

## Architecture

```
Raw documents (RawDocument: id, text, language, source)
        │
        ▼
┌───────────────────────────────────────────────┐
│ Phase 1: Clean + Quality Filter                │
│ Ray Task: clean_and_filter_batch (stateless)   │
│  - Unicode NFC normalization                   │
│  - HTML/URL stripping                          │
│  - Length, alpha-ratio, script-ratio checks     │
│  - Devanagari contamination check (Hindi)      │
│  - Repeated-char / line-duplication heuristics │
└───────────────────────────────────────────────┘
        │  CleanedDocument stream
        ▼
┌───────────────────────────────────────────────┐
│ Phase 1b: Deduplication                        │
│ Ray Actor (sharded): LSHIndexActor             │
│  - Character-shingle MinHash signatures        │
│  - LSH banding → candidate pairs               │
│  - Jaccard confirmation ≥ threshold → drop      │
└───────────────────────────────────────────────┘
        │  deduplicated CleanedDocument stream
        ▼
┌───────────────────────────────────────────────┐
│ Phase 2a: Tokenization (distributed)           │
│ Ray Task: tokenize_batch                       │
│  - HF `tokenizers` BPE, batched, per-worker    │
└───────────────────────────────────────────────┘
        │  List[List[token_id]]
        ▼
┌───────────────────────────────────────────────┐
│ Phase 2b: Sequence Packing (driver, streaming) │
│ SequencePacker                                 │
│  - Concatenate docs + <eos>, no padding        │
│  - Emit exact block_size=4096 token blocks     │
└───────────────────────────────────────────────┘
        │  fixed-size int32 blocks
        ▼
┌───────────────────────────────────────────────┐
│ Output: ShardWriter                            │
│  - np.memmap .bin shards, flat int32           │
│  - metadata.jsonl sidecar per shard            │
└───────────────────────────────────────────────┘
```

### Why Ray Actors *and* Tasks, not just one

Deduplication is the only stage in this pipeline that needs **memory
across calls** — an LSH index has to remember what it's already seen. That
statefulness is why `LSHIndexActor` is a Ray Actor (a long-lived process)
rather than a Task. Everything else — cleaning, filtering, tokenization —
is a pure function of its input batch, so those are plain `@ray.remote`
functions (Tasks), which Ray can schedule and scale far more cheaply than
Actors since they carry no persistent state or lifecycle.

Deduplication is sharded across `num_lsh_shards` `BandShardActor`
processes, but NOT by giving each document a single owning shard.
Instead, EACH of a document's 16 LSH bands is routed independently — by
hashing `(band_idx, bucket_hash)` itself — to whichever actor owns that
exact band-bucket combination (`dedup.band_shard_index`). A single
document therefore participates in up to 16 separate actor interactions,
not one. This is the textbook distributed LSH pattern, and it's what
guarantees that two documents agreeing on ANY band are compared, no
matter what their other bands or doc_ids look like. An earlier,
simpler version of this pipeline gave each document a single owning
shard (chosen from its own signature) — an improvement over routing by
arbitrary `doc_id`, but still capable of missing a pair that only agreed
on a band other than the one used for routing. I reproduced that exact
failure case (a pair that landed on shard 2 vs. shard 6 under single-
owner routing) and confirmed the band-sharded version catches it, on
bands 2, 5, and 15. The cost is a genuine ~16x increase in per-document
actor messages versus single-owner routing, which `pipeline.py` mitigates
by batching an entire chunk's band-probe (and separately, band-insert)
requests per target actor into one remote call rather than one call per
band per document.

### Why character shingles, not word shingles, for MinHash

Hindi text scraped from the web does not always whitespace-tokenize
cleanly — script quirks, missing spaces after scrape/extraction, and mixed
Hindi-English ("Hinglish") content all degrade word-level shingling.
Character n-grams (default n=5) are script-agnostic: they work identically
well on Devanagari and Latin text, and degrade gracefully rather than
silently producing garbage shingles.

### Why the Devanagari script check is *not* `str.isalpha()`

This was a real bug caught during development of this pipeline: Python's
built-in `str.isalpha()` returns `False` for Devanagari combining vowel
signs (matras) and marks (anusvara, visarga, virama), because Unicode
classifies them as category Mn/Mc ("mark"), not "letter" — even though
they are linguistically essential parts of Hindi words. Using
`isalpha()` naively would have systematically under-counted alphabetic
content in *every* Hindi document, silently failing large amounts of
perfectly good Hindi text on the `min_alpha_ratio` check and starving the
training mixture of Hindi data without any visible error. `utils.py`
defines `is_word_char()`, which treats any character in the Devanagari
Unicode block (U+0900–U+097F) as alphabetic regardless of its Unicode
general category, specifically to avoid this failure mode. This is the
kind of bug that is easy to introduce and easy to miss without directly
testing on real Devanagari strings — which is exactly why this codebase
includes hand-run tests exercising exactly this case (see "How this was
validated").

### Why no padding — sequence packing from scratch

The naive approach to preparing fixed-length training sequences is to pad
every document up to `block_size`. For a corpus of short documents, this
can waste 30–60%+ of every training batch's tokens on `<pad>`, which is
pure wasted GPU-hours at pretraining scale. `SequencePacker` instead
treats the tokenized corpus as one continuous stream: documents are
concatenated back-to-back, separated by a single `<eos>` boundary token,
and the stream is cut into exact `block_size`-token blocks wherever it
happens to land — a block may contain the tail of one document, several
short documents, and the start of another.

The `<eos>` token alone does not *enforce* that attention can't cross a
packed boundary — it's just another token id to a vanilla causal attention
implementation. So `SequencePacker` also tracks the in-block position of
every document boundary and `ShardWriter` persists it per-block in
`metadata.jsonl` (`"boundaries"`), giving a training loop what it needs to
build a proper block-diagonal attention mask (or reset position ids) at
each boundary, rather than relying on the model to infer the boundary
purely from having seen `<eos>` during training.

### Why raw memory-mapped `.bin`, not npz/parquet/pickle

The training data loader's hot path needs O(1), zero-copy random access to
any block, at high throughput, without a deserialization step. A flat,
fixed-dtype (`int32`), fixed-stride (`block_size` per row) binary layout
lets the reader do exactly:

```python
arr = np.memmap(shard_path, dtype=np.int32, mode="r").reshape(-1, block_size)
block = arr[random_index]  # zero-copy, OS page cache handles the I/O
```

Any richer container format requires parsing/deserializing on every read,
which is the wrong tradeoff in the hottest loop of the whole training
system. The `metadata.jsonl` sidecar carries everything the flat binary
can't self-describe (block count, block size, dtype, tokenizer version),
so a shard is never ambiguous about how to interpret it.

---

## File layout

| File           | Responsibility                                                        |
|----------------|-------------------------------------------------------------------------|
| `config.py`    | All hyperparameters, thresholds, and sizes — nothing hardcoded elsewhere |
| `utils.py`     | Text cleaning + quality/script-contamination heuristics (pure functions) |
| `dedup.py`     | From-scratch MinHash + LSH, framework-agnostic (no Ray dependency)     |
| `pipeline.py`  | Ray orchestration: Tasks, sharded Actors, sequence packing, shard I/O   |
| `main.py`      | Entry point: synthetic 10K-doc corpus generation + full pipeline run   |

## How to run

```bash
pip install ray numpy tokenizers
python main.py            # runs on 10,000 synthetic documents
python main.py 50000       # or any other document count
```

This is fully offline-runnable: `main.py` trains a small BPE tokenizer
locally on the synthetic corpus (no external downloads), then runs the
complete pipeline and prints a summary report — input document count,
documents surviving quality filtering (with a breakdown of *why* each
dropped document was dropped), duplicates removed, and final shard/token
counts.

## How this was validated

Before wiring the full Ray pipeline, each stage was unit-tested standalone
against hand-constructed cases:

- **Dedup**: confirmed the MinHash Jaccard estimator tracks the true
  Jaccard similarity closely (e.g. estimated 0.617 vs. true 0.626 on a
  test pair), and confirmed genuine near-duplicates are caught by the
  full `LSHDeduplicator.is_duplicate()` path while distinct documents are
  correctly kept.
- **Quality/script filters**: ran clean Hindi, script-contaminated
  ("Hindi"-tagged English text), clean English, and garbage/repeated-char
  documents through `score_document()` and confirmed each was
  kept/dropped for the *correct* reason — this is how the Devanagari
  `isalpha()` bug above was actually caught, not theorized.
- **Sequence packing + shard I/O**: fed documents of varying token
  lengths through `SequencePacker` + `ShardWriter`, then read the written
  `.bin` shards back via `np.memmap` and confirmed exact block shapes, no
  padding tokens, correct `<eos>` boundary placement, and full token
  accounting (every input token accounted for across written blocks plus
  the final leftover buffer). Also confirmed every reported boundary
  position in the metadata sidecar actually holds the `<eos>` token in the
  written shard, so the boundary metadata used for causal masking is
  trustworthy, not just plausible-looking.
- **Band-sharded distributed dedup**: reproduced the exact pair that
  single-owner shard routing sent to different shards (shard 2 vs. shard
  6) and confirmed the band-sharded version correctly matches them.
  Separately, ran a synthetic corpus through the full
  `deduplicate_distributed()` orchestration with near-duplicates
  deliberately placed far apart in document order (to land in different
  processing chunks) and confirmed cross-chunk duplicates are still
  caught — actor stats showed dedup chunks later in a run reporting
  nonzero "cross-chunk dupes" against earlier chunks' inserted state,
  which is the whole point of the redesign. Also caught and diagnosed a
  case where my own test fixtures were flawed (accidentally-similar
  "filler" documents due to template reuse), which surfaced the MinHash
  estimation-noise finding documented in Known Limitations below — a
  useful reminder that verifying against true (non-approximated) Jaccard
  is necessary before trusting any single dedup test case.

## Known limitations / what I'd improve next

Being explicit about these is deliberate — the JD asks candidates to name
"possible improvements to the approach that we couldn't implement," and I
think an honest limitations list is more useful than pretending this is a
finished production system.

### Fixed after review

Two issues below were flagged in a design review and have since been
addressed in this codebase (not just noted as future work):

1. ~~**Sharded LSH can miss cross-shard near-duplicates via doc_id
   routing.**~~ **Fixed with TRUE band-sharded LSH** (not just improved
   routing). An intermediate fix routed each document to a single shard
   based on its own MinHash signature, which helped but didn't fully solve
   the problem: two documents could still match only on a later band while
   disagreeing on the band used for routing, and would still miss each
   other. The current implementation (`dedup.BandBucketStore`,
   `dedup.band_shard_index`, `pipeline.BandShardActor`,
   `pipeline.deduplicate_distributed`) routes EACH of a document's 16
   bands independently, by hashing `(band_idx, bucket_hash)` itself, to
   whichever actor owns that exact combination. Two documents that agree
   on ANY band are now guaranteed to be routed to the same actor for that
   band, regardless of doc_id or their other bands. I verified this
   directly: reproduced the exact pair that the earlier single-owner
   routing sent to different shards (shard 2 vs. shard 6), and confirmed
   the band-sharded version correctly matches them (on bands 2, 5, and 15)
   despite that. The cost is real and worth naming explicitly: routing 16
   bands per document instead of 1 means up to a 16x increase in actor
   messages, mitigated here by batching all of a chunk's band-probe (and
   separately, band-insert) requests per target actor into one remote call
   rather than one call per band. There is also a documented,
   intentional ordering tradeoff: dedup chunks are processed sequentially
   on the driver (not as concurrent Ray tasks) so that one chunk's inserts
   are visible to the next chunk's probes without needing a distributed
   lock -- see `deduplicate_distributed`'s docstring for the full
   reasoning, including how intra-chunk duplicates are caught with a
   cheap local pass before ever touching the actors.
2. ~~**No causal-attention-boundary information for packed sequences.**~~
   **Fixed.** `SequencePacker.add_document()` now returns, for each
   completed block, the in-block token positions of every document
   boundary (`<eos>`) it contains. `ShardWriter` persists these per-block
   in `metadata.jsonl` under `"boundaries"`. Previously the pipeline only
   emitted the `<eos>` token itself and relied on the model to *learn*
   that it means "don't attend backward across this point" — nothing in
   the data enforced it. A training loop now has what it needs to build a
   block-diagonal causal attention mask (or reset position ids) at every
   documented boundary, rather than depending on emergent behavior. Note
   that actually consuming this metadata to build the mask is a training-
   loop responsibility outside this pipeline's scope; RayCure now emits
   the information required to do so correctly.

### Still open

3. **Packing loses the last partial block per run.** The final leftover
   tokens (fewer than `block_size`) are currently either dropped or kept
   as an undersized block, controlled by `drop_last_incomplete_block`. A
   better approach for incremental/resumable pipeline runs is to persist
   that leftover buffer (and its boundary metadata) and prepend it to the
   *next* run's stream. Currently the config makes this an explicit,
   visible choice rather than a silent one.
4. **No content-based mixture weighting yet.** The pipeline currently
   treats every surviving document equally; it doesn't yet implement
   mixture/curriculum control (e.g. upweighting high-quality sources,
   annealing mixture ratios over training). That's a natural next layer
   on top of this pipeline's clean/dedup output.
5. **Quality filtering is heuristic, not model-based.** The JD calls out
   "model-based quality classifiers" as core pretraining-lab data work.
   This pipeline uses fast, interpretable heuristics (script ratio,
   repetition, line duplication); the natural next step is training a
   lightweight classifier (e.g. fastText-style) on a small labeled sample
   and using it as an additional filtering signal, ideally combined with
   these heuristics rather than replacing them.
6. **No contamination detection against eval benchmarks.** This pipeline
   dedupes *within* the training corpus but does not yet check overlap
   against held-out evaluation sets (e.g. MMLU-style benchmarks) — a
   separate but related MinHash/LSH application against a fixed benchmark
   set would reuse most of `dedup.py` directly.
7. **MinHash estimation noise near the similarity threshold.** Found
   while testing the band-sharded rewrite: with `num_permutations=128`,
   individual pairwise Jaccard estimates carry real sampling noise
   (roughly ±0.04 in the vicinity of the 0.8 threshold for these
   parameters). I confirmed this directly — a document pair with true
   Jaccard 0.767 (genuinely below the 0.8 cutoff) produced a MinHash
   *estimate* of 0.805, crossing the threshold and getting flagged as a
   false-positive duplicate; a different pair at true Jaccard 0.756
   produced an estimate of 0.773, correctly staying below. Decisions
   within a few points of the threshold are inherently noisy at this
   permutation count. Two standard mitigations, not yet implemented:
   increase `num_permutations` to tighten the estimator's variance, or
   treat borderline scores (e.g. within 0.03 of the threshold) as
   "uncertain" and route them to a second, more expensive exact-similarity
   check rather than a single hard cutoff.

## Constraints honored

- Pure Ray Core (`@ray.remote` Tasks + Actors) for all distributed
  execution — no Spark, no HF `datasets`, no LangChain.
- MinHash + LSH implemented from scratch in `dedup.py` with native Python
  + NumPy only — no `datasketch` or similar dedup library.
- Custom sequence packing algorithm (`SequencePacker`) — not a call to any
  library's packing utility.
- Output is raw memory-mapped NumPy binary (`.bin`) plus a JSONL metadata
  sidecar, optimized for sequential/random disk I/O in the training loop.
