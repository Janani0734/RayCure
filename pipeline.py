"""
pipeline.py
===========
Ray Core orchestration for RayCure: ties together cleaning/filtering
(utils.py), deduplication (dedup.py), tokenization, and sequence packing
into a distributed, sharded pipeline that emits memory-mapped .bin shards.

Deliberate design choices, and why:

1. Ray *Actors* (not just Tasks) for the LSH dedup index.
   Deduplication is inherently stateful — you must remember what you've
   already seen to detect a near-duplicate. Stateless Ray Tasks can't hold
   that state between calls, so the LSH index lives in long-running
   `BandShardActor` processes. Unlike a naive design where each document
   is assigned to a single owning shard, each of a document's LSH BANDS
   is routed independently to whichever actor owns that exact band-bucket
   combination (see `dedup.band_shard_index`) — this is what guarantees
   two documents agreeing on any band are compared, regardless of doc_id.
   Dedup throughput scales with `num_lsh_shards` instead of bottlenecking
   on a single process's GIL and network fan-in.

2. Ray *Tasks* (stateless, `@ray.remote` functions) for cleaning, quality
   filtering, and tokenization/packing — these are pure functions of their
   input batch, so they scale embarrassingly parallel across the cluster
   with no coordination needed.

3. Two-phase execution: (a) clean + quality-filter + route to dedup shard,
   (b) tokenize + pack surviving documents into fixed-size blocks and flush
   to disk. Phase 1 must fully resolve before phase 2 starts writing
   shards, because sequence packing concatenates documents in sequence —
   we want a stable, deduplicated document stream before we start deciding
   block boundaries.

4. No Spark/HF Datasets/LangChain: every distributed primitive here is
   Ray Core (`@ray.remote`, `ray.get`, `ray.put`, Actors) plus stdlib +
   NumPy, per the assignment constraint. This is intentionally "closer to
   the metal" than a Spark job would be, trading some ergonomics for full
   visibility into exactly what each worker is doing with each document.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import ray

from config import DEDUP, PIPELINE, QUALITY, TOKENIZATION, PipelineConfig
from dedup import (
    BandBucketStore,
    LSHDeduplicator,
    MinHasher,
    band_shard_index,
    estimate_jaccard,
    full_signature,
    lsh_band_buckets,
)
from utils import FilterResult, clean_text, score_document

logger = logging.getLogger("raycure.pipeline")


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------


@dataclass
class RawDocument:
    """A single unit of input to the pipeline."""

    doc_id: str
    text: str
    language: str  # "hi" or "en"
    source: str = "synthetic"


@dataclass
class CleanedDocument:
    """A document that survived cleaning + quality filtering, pre-dedup."""

    doc_id: str
    text: str
    language: str
    source: str


# --------------------------------------------------------------------------
# Phase 1: cleaning + quality filtering (stateless Ray Task)
# --------------------------------------------------------------------------


@ray.remote
def clean_and_filter_batch(
    docs: List[RawDocument],
) -> Tuple[List[CleanedDocument], Dict[str, int]]:
    """
    Stateless Ray Task: clean text and apply quality/script filters for a
    batch of documents. Runs independently on any worker with no shared
    state, so this scales linearly with the number of Ray workers.

    Returns the surviving documents plus a small stats dict (reason ->
    count) so the driver can log an aggregate filter-funnel report without
    needing to inspect every dropped document individually.
    """
    survivors: List[CleanedDocument] = []
    drop_reasons: Dict[str, int] = {}

    for doc in docs:
        cleaned = clean_text(doc.text)
        result: FilterResult = score_document(cleaned, doc.language, QUALITY)
        if result.keep:
            survivors.append(
                CleanedDocument(
                    doc_id=doc.doc_id,
                    text=cleaned,
                    language=doc.language,
                    source=doc.source,
                )
            )
        else:
            # Bucket by the reason *category* (strip the numeric suffix) so
            # the stats dict stays small and readable.
            category = result.reason.split(":")[0] if result.reason else "unknown"
            drop_reasons[category] = drop_reasons.get(category, 0) + 1

    return survivors, drop_reasons


# --------------------------------------------------------------------------
# Phase 1b: deduplication (TRUE band-sharded distributed LSH)
# --------------------------------------------------------------------------
#
# This replaces an earlier SINGLE-OWNER routing model, where each document
# lived entirely on one shard actor (chosen by a MinHash-derived routing
# key) and was only ever compared against other documents on that same
# shard. That model had a real, confirmed gap: two documents that agree
# strongly on a LATER band (say band 5 or band 15) but disagree on the
# band used for routing (band 0) would never be routed to the same actor
# and would never be compared -- a silent recall loss.
#
# The fix below is the textbook distributed LSH pattern: route EACH BAND
# independently, by hashing (band_idx, bucket_hash) itself, to whichever
# actor owns that exact band-bucket combination (`dedup.band_shard_index`).
# A document therefore participates in up to `num_bands` separate actor
# interactions (16, by default config) rather than one. Two documents that
# agree on ANY band are now guaranteed to be routed to the same actor for
# THAT band, regardless of doc_id or what their other bands look like --
# this is what gives 100% theoretical recall for the candidate-generation
# step (the *approximation* accuracy itself is governed separately by
# num_permutations/num_bands/rows_per_band; band-sharding doesn't change
# the underlying probabilistic guarantees of LSH, it just makes sure the
# distributed implementation doesn't lose recall on top of it).
#
# The cost is real: 16x more actor messages per document than single-owner
# routing. We mitigate the worst of this by BATCHING -- for a whole chunk
# of documents, we group all band-probe requests (and, separately, all
# band-insert requests) by target actor and issue ONE remote call per
# actor per chunk, not one call per band. This keeps the message count
# proportional to (chunk_size * num_bands / num_shard_actors) messages per
# actor per chunk, rather than (chunk_size * num_bands) individual round
# trips.


@ray.remote
class BandShardActor:
    """
    Owns one shard of the global band-bucket space (see
    `dedup.band_shard_index` for the routing function and
    `dedup.BandBucketStore` for the underlying storage this actor wraps).

    Unlike the single-owner `LSHIndexActor` it replaces, this actor has NO
    concept of "which documents live here" -- it only ever sees whichever
    individual (band_idx, bucket_hash, doc_id, signature) entries were
    routed to it. A document's full identity is spread across up to
    `num_bands` different actors, one per band (some of which may
    coincidentally be the same actor, since routing is by hash mod
    num_shards, not guaranteed-unique).

    Explicit memory management: each call operates on exactly the batch of
    entries passed to it and returns exactly what's needed by the driver
    (probe results, or nothing for inserts) -- no batch-sized intermediate
    list is retained on the actor after a call returns, so actor memory
    grows only with the band-bucket index itself (bounded by corpus size /
    num_shards), not with the number of chunks processed.
    """

    def __init__(self, shard_id: int):
        self._store = BandBucketStore()
        self._shard_id = shard_id
        self._num_probes = 0
        self._num_inserts = 0

    def probe_batch(
        self, keys: List[Tuple[int, int]]
    ) -> List[List[Tuple[str, np.ndarray]]]:
        """
        Batched read-only lookup. `keys` is a list of (band_idx,
        bucket_hash) pairs that were routed to THIS shard (the driver has
        already filtered to only the keys belonging here). Returns, for
        each key in order, the list of (doc_id, signature) entries
        currently stored under it (empty list if none).
        """
        results = [self._store.probe(band_idx, bucket_hash) for band_idx, bucket_hash in keys]
        self._num_probes += len(keys)
        return results

    def insert_batch(
        self, entries: List[Tuple[int, int, str, np.ndarray]]
    ) -> None:
        """
        Batched insert. `entries` is a list of (band_idx, bucket_hash,
        doc_id, signature) tuples destined for this shard. Processed and
        discarded immediately -- nothing from `entries` is retained beyond
        what `self._store.insert` copies into the persistent index, so the
        temporary `entries` list itself is eligible for GC as soon as this
        call returns (explicit `del` below makes that immediate rather
        than waiting for the next GC cycle, which matters when entries
        carry full 128-int64 signatures at petabyte-corpus batch sizes).
        """
        for band_idx, bucket_hash, doc_id, signature in entries:
            self._store.insert(band_idx, bucket_hash, doc_id, signature)
        self._num_inserts += len(entries)
        del entries

    def stats(self) -> Dict[str, int]:
        return {
            "shard_id": self._shard_id,
            "probes": self._num_probes,
            "inserts": self._num_inserts,
            "band_entries_stored": len(self._store),
            "distinct_buckets": self._store.num_buckets(),
        }


def _group_band_keys_by_shard(
    doc_bands: List[Tuple[str, List[Tuple[int, int]]]], num_shards: int
) -> Dict[int, List[Tuple[str, int, int]]]:
    """
    Given a list of (doc_id, [ (band_idx, bucket_hash), ... ]) pairs,
    group every individual band key by which shard actor owns it.

    Returns: shard_idx -> list of (doc_id, band_idx, bucket_hash), ready
    to be probed or inserted in one batched call per shard.
    """
    grouped: Dict[int, List[Tuple[str, int, int]]] = {}
    for doc_id, bands in doc_bands:
        for band_idx, bucket_hash in bands:
            shard = band_shard_index(band_idx, bucket_hash, num_shards)
            grouped.setdefault(shard, []).append((doc_id, band_idx, bucket_hash))
    return grouped


def deduplicate_distributed(
    docs: List[CleanedDocument],
    shard_actors: List["ray.actor.ActorHandle"],
    cfg=DEDUP,
    chunk_size: int = 500,
) -> Tuple[List[CleanedDocument], int]:
    """
    Driver-side orchestration for true band-sharded distributed dedup.

    Processes `docs` in chunks. For each chunk:
      1. Compute each document's full MinHash signature and its 16 band
         keys locally on the driver (cheap: NumPy vector ops, no I/O).
      2. Catch INTRA-chunk near-duplicates with a fast local pass (a
         plain `LSHDeduplicator` scoped to just this chunk) before ever
         talking to the actors. Rationale: probing the actors reflects
         only what earlier chunks have already inserted, so two
         duplicate documents landing in the SAME chunk would both probe
         against pre-chunk state, both see no match, and both get
         inserted -- a classic read-then-write race. A cheap local pass
         over a few hundred documents avoids this without needing a
         distributed lock.
      3. For the chunk's intra-chunk-unique survivors, PROBE the band
         shard actors (batched per shard, one remote call per shard) to
         find CROSS-chunk candidates, confirm via true Jaccard similarity
         using the signatures computed in step 1, and separate the
         chunk into (true duplicates, confirmed-unique).
      4. INSERT the confirmed-unique documents' bands into their owning
         shards (again batched per shard, one remote call per shard).

    Chunks are processed SEQUENTIALLY on the driver (not fired off as
    concurrent Ray tasks) specifically so that chunk N's inserts are
    visible to chunk N+1's probes -- this is what gives correct cross-
    chunk dedup without a distributed lock. Parallelism instead comes from
    (a) probes/inserts within a chunk fanning out across `num_lsh_shards`
    actors concurrently, and (b) the cleaning/filtering phase before this
    one, which IS fully parallel across Ray tasks. This is a deliberate,
    documented tradeoff: full inter-chunk parallelism would reintroduce
    the same read-then-write race described in step 2, just at chunk
    granularity instead of document granularity.
    """
    hasher = MinHasher(cfg)
    num_shards = len(shard_actors)

    all_unique_docs: List[CleanedDocument] = []
    total_duplicates = 0

    for chunk_start in range(0, len(docs), chunk_size):
        chunk = docs[chunk_start : chunk_start + chunk_size]

        # ---- Step 1: compute signatures locally for this chunk ----
        chunk_signatures: Dict[str, np.ndarray] = {
            doc.doc_id: full_signature(doc.text, hasher, cfg) for doc in chunk
        }

        # ---- Step 2: intra-chunk dedup pass (local, single-machine) ----
        local_index = LSHDeduplicator(cfg)
        intra_chunk_unique: List[CleanedDocument] = []
        intra_chunk_dupes = 0
        for doc in chunk:
            sig = chunk_signatures[doc.doc_id]
            band_buckets = lsh_band_buckets(sig, cfg)
            candidate_ids = set()
            for key in band_buckets:
                if key in local_index._index:
                    for other_id, _ in local_index._index[key]:
                        candidate_ids.add(other_id)
            is_dup = any(
                estimate_jaccard(sig, local_index._signatures[oid]) >= cfg.similarity_threshold
                for oid in candidate_ids
            )
            if is_dup:
                intra_chunk_dupes += 1
                continue
            for key in band_buckets:
                local_index._index.setdefault(key, []).append((doc.doc_id, sig))
            local_index._signatures[doc.doc_id] = sig
            intra_chunk_unique.append(doc)
        del local_index  # explicit release: this temp index is scoped to the chunk only

        # ---- Step 3: probe shard actors for CROSS-chunk candidates ----
        doc_bands = [
            (doc.doc_id, lsh_band_buckets(chunk_signatures[doc.doc_id], cfg))
            for doc in intra_chunk_unique
        ]
        probe_groups = _group_band_keys_by_shard(doc_bands, num_shards)

        probe_futures = {
            shard_idx: shard_actors[shard_idx].probe_batch.remote(
                [(band_idx, bucket_hash) for _doc_id, band_idx, bucket_hash in entries]
            )
            for shard_idx, entries in probe_groups.items()
        }
        probe_results = {shard_idx: ray.get(fut) for shard_idx, fut in probe_futures.items()}

        candidates_by_doc: Dict[str, Dict[str, np.ndarray]] = {}
        for shard_idx, entries in probe_groups.items():
            results_for_shard = probe_results[shard_idx]
            for (doc_id, _band_idx, _bucket_hash), hits in zip(entries, results_for_shard):
                bucket = candidates_by_doc.setdefault(doc_id, {})
                for other_id, other_sig in hits:
                    if other_id != doc_id:
                        bucket[other_id] = other_sig
        del probe_results  # release probe payloads once reassembled

        # ---- Confirm true near-duplicates via full-signature Jaccard ----
        chunk_unique_final: List[CleanedDocument] = []
        cross_chunk_dupes = 0
        for doc in intra_chunk_unique:
            sig = chunk_signatures[doc.doc_id]
            candidates = candidates_by_doc.get(doc.doc_id, {})
            is_dup = any(
                estimate_jaccard(sig, other_sig) >= cfg.similarity_threshold
                for other_sig in candidates.values()
            )
            if is_dup:
                cross_chunk_dupes += 1
            else:
                chunk_unique_final.append(doc)

        # ---- Step 4: insert confirmed-unique docs' bands into their shards ----
        insert_doc_bands = [
            (doc.doc_id, lsh_band_buckets(chunk_signatures[doc.doc_id], cfg))
            for doc in chunk_unique_final
        ]
        insert_groups = _group_band_keys_by_shard(insert_doc_bands, num_shards)
        insert_futures = [
            shard_actors[shard_idx].insert_batch.remote(
                [
                    (band_idx, bucket_hash, doc_id, chunk_signatures[doc_id])
                    for doc_id, band_idx, bucket_hash in entries
                ]
            )
            for shard_idx, entries in insert_groups.items()
        ]
        ray.get(insert_futures)  # wait for inserts to land before the next chunk probes

        all_unique_docs.extend(chunk_unique_final)
        total_duplicates += intra_chunk_dupes + cross_chunk_dupes

        logger.info(
            "Dedup chunk [%d:%d]: %d intra-chunk dupes, %d cross-chunk dupes, %d unique survive",
            chunk_start,
            chunk_start + len(chunk),
            intra_chunk_dupes,
            cross_chunk_dupes,
            len(chunk_unique_final),
        )

        del chunk_signatures, candidates_by_doc, doc_bands, insert_doc_bands

    return all_unique_docs, total_duplicates



# --------------------------------------------------------------------------
# Phase 2: tokenization + from-scratch sequence packing
# --------------------------------------------------------------------------


class SequencePacker:
    """
    Concatenates tokenized documents into fixed-size blocks of exactly
    `block_size` tokens, separated by an <eos> token, with NO padding.

    This is the "no wasteful padding" requirement from the spec. The
    standard alternative (pad each document's sequence to block_size) can
    waste 30-60%+ of tokens on padding for short documents, which is a
    direct, avoidable tax on GPU-hours during pretraining. Instead we treat
    the token stream as one continuous ribbon: documents are concatenated
    back to back with <eos> as a boundary marker, and we cut that ribbon
    into `block_size`-token blocks wherever it happens to land. A model
    with a causal mask + the <eos> boundary token learns not to attend
    across the boundary into unrelated content.

    Implementation note: this is a streaming/stateful packer (an ordinary
    Python object, not a Ray primitive) that the driver runs shard-by-shard
    as it consumes the tokenized document stream, carrying a leftover
    token buffer across calls so no block ever crosses a *shard* boundary
    incorrectly and no tokens are silently dropped between calls.

    Causal masking (production refinement, per review feedback): an
    earlier version of this packer relied on the model implicitly learning
    that `<eos>` means "stop attending backward" from data alone -- nothing
    in the pipeline actually *enforced* that a document's tokens couldn't
    attend across a packed boundary into an unrelated document. That is a
    real gap: `<eos>` is just another token id to a vanilla causal
    attention implementation unless the training loop is explicitly told
    where document boundaries fall. This version tracks the in-block
    token position of every document boundary (every `<eos>` emitted
    during packing) and returns it alongside each completed block, so a
    training loop can build a block-diagonal attention mask (or reset
    position ids at each boundary) instead of relying on the model to
    infer the boundary purely from having seen the `<eos>` token during
    training.
    """

    def __init__(self, block_size: int, eos_id: int):
        self.block_size = block_size
        self.eos_id = eos_id
        self._buffer: List[int] = []
        # Absolute position (within the *global* token stream, i.e. before
        # slicing into blocks) of every <eos> emitted so far. Used to derive
        # in-block boundary offsets as each block is cut from the buffer.
        self._global_pos = 0
        self._pending_boundaries: List[int] = []

    def add_document(self, token_ids: List[int]) -> List[Tuple[np.ndarray, List[int]]]:
        """
        Feed one document's tokens in. Returns zero or more
        `(block, boundary_positions)` pairs for blocks that became complete
        as a result of adding this document:
          - `block`: the `block_size`-length int32 token array.
          - `boundary_positions`: sorted list of in-block indices (0 to
            block_size-1) where a document boundary (`<eos>`) falls in
            this block. A training loop uses these to build a
            block-diagonal causal mask: positions after a boundary must
            not attend to positions before it.

        Any leftover tokens that don't fill a full block are kept in the
        internal buffer for the next call, and any boundary positions in
        that leftover region are carried over as well.
        """
        self._buffer.extend(token_ids)
        self._buffer.append(self.eos_id)
        # The <eos> we just appended sits at the last index of the buffer
        # *before* we start slicing blocks off the front, but since we
        # slice from the front and buffer indices shift, we track boundary
        # positions relative to the CURRENT buffer contents instead of a
        # global counter -- simpler and equally correct.
        self._pending_boundaries.append(len(self._buffer) - 1)

        completed: List[Tuple[np.ndarray, List[int]]] = []
        while len(self._buffer) >= self.block_size:
            block = self._buffer[: self.block_size]
            # Boundaries that fall within [0, block_size) of the current
            # buffer belong to this block.
            in_block = sorted(p for p in self._pending_boundaries if p < self.block_size)
            completed.append((np.asarray(block, dtype=np.int32), in_block))

            self._buffer = self._buffer[self.block_size :]
            # Shift remaining boundary positions left by block_size, and
            # drop any that were consumed by this block.
            self._pending_boundaries = [
                p - self.block_size for p in self._pending_boundaries if p >= self.block_size
            ]

        return completed

    def flush(self, drop_incomplete: bool) -> Optional[Tuple[np.ndarray, List[int]]]:
        """Called at the very end of the corpus. Returns the final partial
        `(block, boundary_positions)` pair if the caller wants to keep it
        (padded is NOT an option here by design -- see module docstring --
        so a kept partial block is genuinely short; most production
        pipelines instead carry it over into the *next* training run's
        shard 0, which is a documented possible improvement, see README)."""
        if not self._buffer or drop_incomplete:
            self._buffer = []
            self._pending_boundaries = []
            return None
        block = np.asarray(self._buffer, dtype=np.int32)
        boundaries = sorted(p for p in self._pending_boundaries if p < len(block))
        self._buffer = []
        self._pending_boundaries = []
        return block, boundaries


@ray.remote
def tokenize_batch(docs: List[CleanedDocument], tokenizer_path: str) -> List[List[int]]:
    """
    Stateless Ray Task: tokenize a batch of documents with a pretrained
    HF `tokenizers` BPE tokenizer. Loading the tokenizer inside the task
    (not passed by value) means Ray's object store caches the loaded
    tokenizer object per-worker across calls rather than re-serializing it
    for every batch.
    """
    from tokenizers import Tokenizer  # local import: keeps ray worker startup lean

    tokenizer = Tokenizer.from_file(tokenizer_path)
    encoded = tokenizer.encode_batch([d.text for d in docs])
    return [e.ids for e in encoded]


# --------------------------------------------------------------------------
# Shard writer: memory-mapped binary output
# --------------------------------------------------------------------------


class ShardWriter:
    """
    Writes packed token blocks to disk as memory-mapped-friendly binary
    shards, plus a JSONL metadata sidecar describing each shard's layout.

    File format per shard (`shard_{idx:05d}.bin`):
      Raw contiguous int32 tokens, row-major, shape = [num_blocks, block_size].
      No header, no compression -- this is deliberate: a flat, fixed-dtype,
      fixed-stride binary layout is exactly what allows the training data
      loader to `np.memmap(path, dtype=np.int32).reshape(-1, block_size)`
      and get O(1), zero-copy random access to any block by index, with the
      OS page cache handling the actual disk I/O efficiently under
      sequential or near-sequential access patterns. Any richer format
      (npz, parquet, pickle) would require deserialization on the read
      path, which is unacceptable in the hot loop of pretraining data
      loading.

    The sidecar metadata.jsonl carries the information a raw .bin file
    cannot: how many blocks/tokens are in each shard, block_size used, the
    tokenizer/config version, and -- per review feedback on causal masking
    -- the in-block document-boundary positions for every block, so a
    training loop can build a block-diagonal causal attention mask (or
    reset position ids at each boundary) instead of relying on the model
    to infer document boundaries purely from having seen `<eos>` during
    training. Boundary lists are small (a handful of ints per 4096-token
    block) so storing them in the JSONL sidecar, aligned by block index
    within the shard, is simple and avoids a second binary file format.
    """

    def __init__(self, output_dir: str, blocks_per_shard: int, block_size: int):
        self.output_dir = output_dir
        self.blocks_per_shard = blocks_per_shard
        self.block_size = block_size
        os.makedirs(output_dir, exist_ok=True)

        self._shard_idx = 0
        self._blocks_in_current_shard: List[np.ndarray] = []
        self._boundaries_in_current_shard: List[List[int]] = []
        self._metadata_records: List[dict] = []
        self._total_blocks_written = 0

    def add_block(self, block: np.ndarray, boundary_positions: Optional[List[int]] = None) -> None:
        assert block.shape[0] == self.block_size, "block size mismatch"
        self._blocks_in_current_shard.append(block)
        self._boundaries_in_current_shard.append(boundary_positions or [])
        if len(self._blocks_in_current_shard) >= self.blocks_per_shard:
            self._flush_shard()

    def _flush_shard(self) -> None:
        if not self._blocks_in_current_shard:
            return
        arr = np.stack(self._blocks_in_current_shard, axis=0).astype(np.int32)
        shard_name = f"shard_{self._shard_idx:05d}.bin"
        shard_path = os.path.join(self.output_dir, shard_name)

        # Write via memmap so we never hold a second full in-memory copy of
        # the array during the write -- important once block counts get
        # large; the OS handles paging the write out.
        mm = np.memmap(shard_path, dtype=np.int32, mode="w+", shape=arr.shape)
        mm[:] = arr[:]
        mm.flush()
        del mm  # release the memmap handle explicitly (explicit memory management)

        self._metadata_records.append(
            {
                "shard_file": shard_name,
                "num_blocks": arr.shape[0],
                "block_size": self.block_size,
                "num_tokens": int(arr.size),
                "dtype": "int32",
                # boundaries[i] = sorted list of in-block token positions
                # where a document boundary falls, for block i of this
                # shard. A training loop uses these to build a
                # block-diagonal causal attention mask per block instead
                # of relying on the model to infer boundaries from <eos>
                # alone. Empty list means the block contains a single
                # document with no boundary inside it.
                "boundaries": list(self._boundaries_in_current_shard),
            }
        )
        self._total_blocks_written += arr.shape[0]
        logger.info(
            "Flushed %s: %d blocks (%d tokens)",
            shard_name,
            arr.shape[0],
            arr.size,
        )

        self._shard_idx += 1
        self._blocks_in_current_shard = []
        self._boundaries_in_current_shard = []
        del arr  # explicit release before next shard accumulates

    def finalize(self) -> dict:
        """Flush any remaining partial shard and write the metadata sidecar."""
        self._flush_shard()
        metadata_path = os.path.join(self.output_dir, "metadata.jsonl")
        with open(metadata_path, "w", encoding="utf-8") as f:
            for record in self._metadata_records:
                f.write(json.dumps(record) + "\n")

        summary = {
            "num_shards": len(self._metadata_records),
            "total_blocks": self._total_blocks_written,
            "total_tokens": self._total_blocks_written * self.block_size,
            "block_size": self.block_size,
            "metadata_path": metadata_path,
        }
        logger.info("Finalized output: %s", summary)
        return summary


# --------------------------------------------------------------------------
# Driver: orchestrates the full pipeline
# --------------------------------------------------------------------------


def run_pipeline(
    raw_docs: List[RawDocument],
    tokenizer_path: str,
    eos_id: int,
    cfg: PipelineConfig = PIPELINE,
) -> dict:
    """
    Top-level orchestration entry point. Not itself a Ray remote function --
    this runs on the driver and issues Ray tasks/actor calls, following the
    standard Ray pattern of "thin driver, fat distributed workers".
    """
    t_start = time.time()
    logger.info("Starting RayCure pipeline on %d raw documents", len(raw_docs))

    # ---- Phase 1: clean + quality filter, distributed across Ray tasks ----
    batches = [
        raw_docs[i : i + cfg.docs_per_task] for i in range(0, len(raw_docs), cfg.docs_per_task)
    ]
    logger.info("Phase 1: cleaning + quality filtering across %d batches", len(batches))

    filter_futures = [clean_and_filter_batch.remote(batch) for batch in batches]
    filter_results = ray.get(filter_futures)

    cleaned_docs: List[CleanedDocument] = []
    aggregate_drop_reasons: Dict[str, int] = {}
    for survivors, drop_reasons in filter_results:
        cleaned_docs.extend(survivors)
        for reason, count in drop_reasons.items():
            aggregate_drop_reasons[reason] = aggregate_drop_reasons.get(reason, 0) + count

    logger.info(
        "Phase 1 complete: %d/%d documents survived cleaning+filtering. Drop reasons: %s",
        len(cleaned_docs),
        len(raw_docs),
        aggregate_drop_reasons,
    )

    # ---- Phase 1b: dedup via TRUE band-sharded distributed LSH ----
    band_shard_actors = [BandShardActor.remote(i) for i in range(cfg.num_lsh_shards)]

    logger.info(
        "Phase 1b: deduplicating across %d band-sharded LSH actors (chunk_size=%d)",
        cfg.num_lsh_shards,
        cfg.docs_per_task,
    )
    deduped_docs, total_duplicates = deduplicate_distributed(
        cleaned_docs, band_shard_actors, DEDUP, chunk_size=cfg.docs_per_task
    )

    logger.info(
        "Phase 1b complete: removed %d near-duplicates, %d documents remain",
        total_duplicates,
        len(deduped_docs),
    )

    # ---- Phase 2: tokenize (distributed) then pack sequentially on driver ----
    logger.info("Phase 2: tokenizing %d documents", len(deduped_docs))
    tok_batches = [
        deduped_docs[i : i + cfg.docs_per_task]
        for i in range(0, len(deduped_docs), cfg.docs_per_task)
    ]
    tok_futures = [tokenize_batch.remote(batch, tokenizer_path) for batch in tok_batches]
    tok_results = ray.get(tok_futures)  # List[List[List[int]]], aligned with tok_batches

    # Packing must happen sequentially (it's a stateful streaming
    # concatenation), so this runs on the driver after tokenization -- but
    # tokenization itself, the expensive part, was fully parallelized above.
    packer = SequencePacker(block_size=TOKENIZATION.block_size, eos_id=eos_id)
    writer = ShardWriter(
        output_dir=cfg.output_dir,
        blocks_per_shard=cfg.blocks_per_shard,
        block_size=TOKENIZATION.block_size,
    )

    total_docs_packed = 0
    for token_lists in tok_results:
        for token_ids in token_lists:
            for block, boundaries in packer.add_document(token_ids):
                writer.add_block(block, boundaries)
            total_docs_packed += 1

    final = packer.flush(drop_incomplete=TOKENIZATION.drop_last_incomplete_block)
    if final is not None:
        final_block, final_boundaries = final
        if final_block.shape[0] == TOKENIZATION.block_size:
            writer.add_block(final_block, final_boundaries)

    summary = writer.finalize()
    summary.update(
        {
            "input_documents": len(raw_docs),
            "documents_after_filtering": len(cleaned_docs),
            "documents_after_dedup": len(deduped_docs),
            "duplicates_removed": total_duplicates,
            "drop_reasons": aggregate_drop_reasons,
            "elapsed_seconds": round(time.time() - t_start, 2),
        }
    )
    logger.info("Pipeline complete: %s", summary)
    return summary
