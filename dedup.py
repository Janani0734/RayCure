"""
dedup.py
========
From-scratch MinHash + LSH (Locality Sensitive Hashing) near-duplicate
detection, implemented with native Python + NumPy only.

Why MinHash+LSH and not exact hashing:
Exact-hash dedup (e.g. SHA256 of the whole document) only catches byte-
identical documents. Real web dumps are full of *near*-duplicates — the
same article re-published with a different ad banner, a page scraped twice
with a timestamp changed, boilerplate-wrapped copies. MinHash estimates the
Jaccard similarity between the *shingle sets* of two documents cheaply, and
LSH banding lets us find likely-similar pairs without the O(n^2) pairwise
comparison that would be intractable at petabyte scale.

Algorithm recap:
  1. Represent each document as a set of character n-gram "shingles".
  2. For each of `num_permutations` independent hash functions, compute the
     minimum hash value over all shingles in the document -> this vector of
     minima is the document's MinHash "signature". Two documents' expected
     fraction of matching signature positions is an unbiased estimator of
     their true Jaccard similarity.
  3. Split the signature into `num_bands` bands of `rows_per_band` rows
     each. Hash each band to a bucket. If two documents land in the same
     bucket for ANY band, they are a "candidate pair" — worth checking more
     closely (or, as here, directly treated as a duplicate above a
     threshold since banding parameters are tuned for high precision).
"""

from __future__ import annotations

import hashlib
import logging
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np

from config import DedupConfig

logger = logging.getLogger("raycure.dedup")


def get_shingles(text: str, shingle_size: int) -> Set[str]:
    """
    Build the set of character n-gram shingles for a document.

    Character shingles (not word shingles) are used deliberately: Hindi
    text extracted from the web frequently lacks clean whitespace
    tokenization (script does not always separate words the way Latin
    scripts do, and scrape artifacts compound this), so word-level
    shingling would silently degrade for Hindi documents. Character
    n-grams are script-agnostic and degrade gracefully.
    """
    if len(text) < shingle_size:
        return {text} if text else set()
    return {text[i : i + shingle_size] for i in range(len(text) - shingle_size + 1)}


class MinHasher:
    """
    Computes MinHash signatures using `num_permutations` independent
    universal hash functions of the form h(x) = (a*x + b) mod p, applied to
    a base hash of each shingle. This is the classic "one hash function +
    many random linear permutations" trick, which avoids needing hundreds
    of genuinely distinct hash algorithms.
    """

    def __init__(self, cfg: DedupConfig, seed: int = 1337):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        # Random coefficients for `num_permutations` universal hash functions.
        # a must be nonzero mod p.
        self.a = rng.integers(1, cfg.hash_prime - 1, size=cfg.num_permutations, dtype=np.int64)
        self.b = rng.integers(0, cfg.hash_prime - 1, size=cfg.num_permutations, dtype=np.int64)

    @staticmethod
    def _base_hash(shingle: str) -> int:
        """Deterministic 32-bit base hash for a shingle (stdlib hashlib,
        so results are stable across Python processes/machines — unlike
        Python's built-in `hash()`, which is randomized per-process)."""
        digest = hashlib.md5(shingle.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], byteorder="big", signed=False)

    def signature(self, shingles: Set[str]) -> np.ndarray:
        """
        Compute the MinHash signature (shape: [num_permutations]) for a set
        of shingles. Returns an array of `max_hash_value` (i.e. +inf
        sentinel) for empty input, so downstream code can detect degenerate
        documents.
        """
        if not shingles:
            return np.full(self.cfg.num_permutations, self.cfg.max_hash_value, dtype=np.int64)

        base_hashes = np.array([self._base_hash(s) for s in shingles], dtype=np.int64)
        # Broadcast: for each of the num_permutations hash functions, compute
        # h(x) for every shingle, then take the min across shingles.
        # Shape: [num_shingles, num_permutations]
        permuted = (
            np.mod(
                self.a[None, :] * base_hashes[:, None] + self.b[None, :],
                self.cfg.hash_prime,
            )
        )
        return permuted.min(axis=0)


def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Unbiased Jaccard similarity estimate: fraction of signature
    positions where the two MinHash signatures agree."""
    return float(np.mean(sig_a == sig_b))


def lsh_band_buckets(signature: np.ndarray, cfg: DedupConfig) -> List[Tuple[int, int]]:
    """
    Split a MinHash signature into bands and hash each band to a bucket id.

    Returns a list of (band_index, bucket_hash) tuples. Two documents that
    share ANY (band_index, bucket_hash) pair are LSH "candidates" for
    near-duplication.
    """
    buckets = []
    for band_idx in range(cfg.num_bands):
        start = band_idx * cfg.rows_per_band
        end = start + cfg.rows_per_band
        band_values = signature[start:end]
        # Hash the band's values together into a single bucket id.
        band_bytes = band_values.tobytes()
        bucket_hash = int.from_bytes(
            hashlib.md5(band_bytes).digest()[:8], byteorder="big", signed=False
        )
        buckets.append((band_idx, bucket_hash))
    return buckets


# --------------------------------------------------------------------------
# True band-sharded LSH primitives
# --------------------------------------------------------------------------
#
# The previous version of this pipeline used SINGLE-OWNER document routing:
# each document, in its entirety, was assigned to exactly one shard actor
# (via a MinHash-derived routing key), and all 16 of its bands were
# compared only against other documents that happened to land on that same
# shard. That is a real, documented limitation: two documents can match
# strongly on band 7 but disagree on the routing key (band 0), and never
# get compared, because they live on different actors entirely.
#
# True band-sharded LSH fixes this by giving up on "one document, one
# shard" entirely. Instead, EACH BAND of a document's signature is routed
# independently, by hashing the (band_idx, bucket_hash) pair itself, to
# whichever actor owns that exact band-bucket combination. A single
# document therefore participates in up to `num_bands` (16, by config)
# separate actor interactions, not one. Two documents that agree on ANY
# band are now guaranteed to be routed to the same actor for THAT band,
# regardless of what their other bands or their doc_ids look like. This is
# the textbook distributed LSH pattern and is what gives 100% theoretical
# recall for the LSH candidate-generation step (not to be confused with
# accuracy of the *approximation* itself, which is governed separately by
# num_permutations/num_bands/rows_per_band, per the module docstring's
# S-curve discussion).
#
# The cost is real too: routing 16 bands instead of 1 document means up to
# a 16x increase in the number of actor messages per document. This is a
# genuine engineering tradeoff (accuracy/recall vs. network fan-out), and
# it's the one to name explicitly in an interview: "single-owner routing
# minimizes cross-actor communication at the cost of missed cross-shard
# duplicates; band-sharded routing guarantees recall at the cost of ~16x
# message volume." Batching all of a chunk's band-probe/insert requests
# per target actor into single remote calls (rather than one call per
# band) is how this implementation keeps that fan-out from becoming a
# message-count explosion in practice -- see pipeline.py.


def band_shard_index(band_idx: int, bucket_hash: int, num_shards: int) -> int:
    """
    Deterministically route a single (band_idx, bucket_hash) pair to one of
    `num_shards` actors. Every document that produces this exact
    (band_idx, bucket_hash) pair -- regardless of doc_id or which other
    bands it has -- routes to the same actor, which is precisely the
    property that makes band-sharded LSH correct: it's what guarantees two
    documents agreeing on this band will always be compared.
    """
    key_bytes = f"{band_idx}:{bucket_hash}".encode("utf-8")
    h = int.from_bytes(hashlib.md5(key_bytes).digest()[:8], byteorder="big", signed=False)
    return h % num_shards


def full_signature(text: str, hasher: "MinHasher", cfg: DedupConfig) -> np.ndarray:
    """Convenience wrapper: shingle a document and compute its full MinHash
    signature in one call. Used by the pipeline driver when preparing a
    batch of documents for band-sharded dedup."""
    shingles = get_shingles(text, cfg.shingle_size)
    return hasher.signature(shingles)


class BandBucketStore:
    """
    Framework-agnostic storage for ONE shard of the global band-bucket
    space, i.e. the state owned by a single band-sharded LSH actor.

    Unlike `LSHDeduplicator` (below), which stores a document's full
    signature once under every band it produces, `BandBucketStore` only
    ever sees the bands that were routed to it: an actor holding this
    store has no idea what a document's *other* bands look like, only the
    handful of (band_idx, bucket_hash) entries actually sent to it by
    `band_shard_index()`. This is intentional -- it's what keeps any one
    shard's memory footprint bounded to roughly (total bands in the
    corpus) / num_shards, rather than (total documents) regardless of
    shard count.

    This class has zero Ray dependency, exactly like `LSHDeduplicator`, so
    it can be embedded inside a Ray Actor (see pipeline.BandShardActor)
    without any framework coupling, and unit-tested standalone.
    """

    def __init__(self):
        # (band_idx, bucket_hash) -> list of (doc_id, full_signature)
        # We keep the FULL signature alongside each entry (not just the
        # doc_id) because Jaccard confirmation needs to compare full
        # signatures, and a given actor only ever sees the subset of
        # documents whose bands were routed to it -- it cannot look up a
        # signature anywhere else.
        self._buckets: Dict[Tuple[int, int], List[Tuple[str, np.ndarray]]] = {}

    def probe(self, band_idx: int, bucket_hash: int) -> List[Tuple[str, np.ndarray]]:
        """Read-only lookup: return whatever is currently stored under this
        exact band-bucket key (a shallow copy, so callers can't mutate our
        internal state by accident)."""
        return list(self._buckets.get((band_idx, bucket_hash), []))

    def insert(self, band_idx: int, bucket_hash: int, doc_id: str, signature: np.ndarray) -> None:
        self._buckets.setdefault((band_idx, bucket_hash), []).append((doc_id, signature))

    def __len__(self) -> int:
        """Total number of (band-entry) records held by this shard -- NOT
        the number of distinct documents, since one document contributes
        up to num_bands entries across (potentially) many shards."""
        return sum(len(v) for v in self._buckets.values())

    def num_buckets(self) -> int:
        return len(self._buckets)


class LSHDeduplicator:
    """
    Single-machine, in-memory, single-owner LSH index -- the reference
    implementation used by pipeline.py BEFORE the move to true band-
    sharded distributed LSH. Kept here as a standalone, framework-free
    utility: useful for small-scale/local dedup, quick unit tests, and as
    a clear baseline to contrast against the distributed version when
    explaining the tradeoff (see module-level comment above
    `band_shard_index`). The distributed pipeline in pipeline.py does NOT
    use this class for its main dedup path any more -- see
    `BandBucketStore` and `pipeline.BandShardActor` for that.

    This class is intentionally decoupled from Ray: it has zero dependency
    on ray.* APIs, so it can be unit-tested standalone (see the bottom of
    this file / tests) and reused inside an Actor without ceremony.
    """

    def __init__(self, cfg: DedupConfig):
        self.cfg = cfg
        self.hasher = MinHasher(cfg)
        # bucket_key -> list of (doc_id, signature) already seen in this bucket
        self._index: Dict[Tuple[int, int], List[Tuple[str, np.ndarray]]] = {}
        # doc_id -> signature, kept so we can do the final Jaccard confirmation
        self._signatures: Dict[str, np.ndarray] = {}

    def is_duplicate(self, doc_id: str, text: str) -> Tuple[bool, str | None]:
        """
        Check a document against the index. If it's a near-duplicate of an
        already-indexed document, returns (True, original_doc_id) and does
        NOT insert it. Otherwise inserts it and returns (False, None).

        Two-stage check (standard LSH practice):
          1. Cheap stage: do any of this doc's band-buckets collide with an
             existing doc's band-buckets? (candidate generation)
          2. Precise stage: for each candidate, confirm with full-signature
             Jaccard estimate >= similarity_threshold, to filter out the
             rare LSH false positive before we commit to dropping data.
        """
        shingles = get_shingles(text, self.cfg.shingle_size)
        sig = self.hasher.signature(shingles)
        band_buckets = lsh_band_buckets(sig, self.cfg)

        candidate_ids: Set[str] = set()
        for key in band_buckets:
            if key in self._index:
                for other_id, _other_sig in self._index[key]:
                    candidate_ids.add(other_id)

        for other_id in candidate_ids:
            other_sig = self._signatures[other_id]
            sim = estimate_jaccard(sig, other_sig)
            if sim >= self.cfg.similarity_threshold:
                return True, other_id

        # Not a duplicate -> insert into every band bucket.
        for key in band_buckets:
            self._index.setdefault(key, []).append((doc_id, sig))
        self._signatures[doc_id] = sig
        return False, None

    def __len__(self) -> int:
        return len(self._signatures)
