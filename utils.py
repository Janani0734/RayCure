"""
utils.py
========
Text cleaning and quality-filtering heuristics, including Indic (Devanagari)
script-contamination checks.

These functions are pure and stateless by design: given the same document
and config, they always return the same decision. This matters for a
pretraining pipeline — "why was this document dropped" must always be
reproducible from the code + config alone, not from any hidden state.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from config import QualityConfig

logger = logging.getLogger("raycure.utils")

# --------------------------------------------------------------------------
# Unicode block boundaries used for script detection.
# Devanagari block: U+0900 to U+097F (covers Hindi, Marathi, Sanskrit, etc.)
# Basic Latin letters: A-Z, a-z
# --------------------------------------------------------------------------
_DEVANAGARI_RANGE = (0x0900, 0x097F)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MULTI_WHITESPACE_RE = re.compile(r"\s+")
_MULTI_PUNCT_RE = re.compile(r"([!?.,;:])\1{2,}")


@dataclass
class FilterResult:
    """Outcome of running a document through the quality/script filters."""

    keep: bool
    reason: Optional[str] = None  # populated only when keep=False, for audit logs


def is_devanagari_char(ch: str) -> bool:
    """True if a single character falls in the Devanagari Unicode block."""
    cp = ord(ch)
    return _DEVANAGARI_RANGE[0] <= cp <= _DEVANAGARI_RANGE[1]


def is_latin_char(ch: str) -> bool:
    """True if a single character is a basic Latin letter (A-Z, a-z)."""
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z")


def is_word_char(ch: str) -> bool:
    """
    True if a character should count as "alphabetic content" for the
    purposes of alpha-ratio / script-ratio scoring.

    Deliberately broader than str.isalpha(): Devanagari combining vowel
    signs (matras) and marks (anusvara, visarga, virama) are Unicode
    category Mn/Mc ("mark"), NOT "letter" -- so Python's built-in
    isalpha() returns False for them. But these characters are
    linguistically essential parts of Hindi words. Using plain isalpha()
    would systematically undercount alpha content in EVERY Hindi document
    and could wrongly fail documents on `min_alpha_ratio`, silently
    starving the pretraining mixture of Hindi data. We therefore treat any
    character inside the Devanagari Unicode block as a word character,
    regardless of its Unicode general category, in addition to the
    standard isalpha() check for other scripts.
    """
    if is_devanagari_char(ch):
        return True
    return ch.isalpha()


def clean_text(raw_text: str) -> str:
    """
    Normalize raw scraped text before quality scoring / hashing / tokenization.

    Steps (in order, each is intentionally conservative — we strip obvious
    scrape artifacts but never rewrite semantic content):
      1. Unicode NFC normalization (critical for Devanagari, which has
         combining vowel signs / matras that can be encoded in multiple
         equivalent byte sequences — NFC collapses them to a canonical form
         so identical-looking text hashes identically).
      2. Strip residual HTML tags that survived upstream extraction.
      3. Strip bare URLs (they add no pretraining signal and inflate
         near-duplicate false negatives).
      4. Collapse runs of whitespace to a single space.
      5. Collapse excessive repeated punctuation ("!!!!!!" -> "!!!").
      6. Strip leading/trailing whitespace.
    """
    text = unicodedata.normalize("NFC", raw_text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _MULTI_WHITESPACE_RE.sub(" ", text)
    text = _MULTI_PUNCT_RE.sub(r"\1\1\1", text)
    return text.strip()


def _script_ratios(text: str) -> tuple[float, float, float]:
    """
    Returns (alpha_ratio, devanagari_ratio, latin_ratio) computed over the
    document's alphabetic characters only (ratios among alphabetic chars,
    not among all characters, so punctuation-heavy-but-clean text doesn't
    get unfairly penalized on the script check).
    """
    if not text:
        return 0.0, 0.0, 0.0

    total_chars = len(text)
    alpha_chars = [ch for ch in text if is_word_char(ch)]
    alpha_ratio = len(alpha_chars) / total_chars if total_chars else 0.0

    if not alpha_chars:
        return alpha_ratio, 0.0, 0.0

    dev_count = sum(1 for ch in alpha_chars if is_devanagari_char(ch))
    lat_count = sum(1 for ch in alpha_chars if is_latin_char(ch))

    return (
        alpha_ratio,
        dev_count / len(alpha_chars),
        lat_count / len(alpha_chars),
    )


def _max_repeated_char_ratio(text: str) -> float:
    """Length of the longest run of a single repeated character, as a
    fraction of total document length. Catches 'aaaaaaa...' / '========'
    scrape artifacts that pass alpha-ratio checks."""
    if not text:
        return 0.0
    max_run = 1
    current_run = 1
    for i in range(1, len(text)):
        if text[i] == text[i - 1]:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1
    return max_run / len(text)


def _line_duplication_ratio(text: str) -> float:
    """Fraction of non-empty lines that are exact duplicates of another
    line in the same document (nav bars, cookie banners, etc.)."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) < 2:
        return 0.0
    counts = Counter(lines)
    duplicated = sum(c for c in counts.values() if c > 1)
    return duplicated / len(lines)


def _mean_word_length(text: str) -> float:
    words = text.split()
    if not words:
        return 0.0
    return sum(len(w) for w in words) / len(words)


def score_document(text: str, language: str, cfg: QualityConfig) -> FilterResult:
    """
    Run the full quality + script-contamination gauntlet on a single cleaned
    document. Returns the first failing check (short-circuit) so filter
    logs clearly attribute *why* a document was dropped — important for
    debugging mixture composition later.
    """
    n_chars = len(text)

    if n_chars < cfg.min_doc_chars:
        return FilterResult(False, f"too_short:{n_chars}")
    if n_chars > cfg.max_doc_chars:
        return FilterResult(False, f"too_long:{n_chars}")

    alpha_ratio, dev_ratio, lat_ratio = _script_ratios(text)
    if alpha_ratio < cfg.min_alpha_ratio:
        return FilterResult(False, f"low_alpha_ratio:{alpha_ratio:.3f}")

    if language == "hi" and dev_ratio < cfg.min_devanagari_ratio:
        return FilterResult(False, f"script_contamination_hi:{dev_ratio:.3f}")
    if language == "en" and lat_ratio < cfg.min_latin_ratio:
        return FilterResult(False, f"script_contamination_en:{lat_ratio:.3f}")

    repeat_ratio = _max_repeated_char_ratio(text)
    if repeat_ratio > cfg.max_repeated_char_ratio:
        return FilterResult(False, f"repeated_chars:{repeat_ratio:.3f}")

    dup_ratio = _line_duplication_ratio(text)
    if dup_ratio > cfg.max_line_duplication_ratio:
        return FilterResult(False, f"line_duplication:{dup_ratio:.3f}")

    mwl = _mean_word_length(text)
    if not (cfg.min_mean_word_length <= mwl <= cfg.max_mean_word_length):
        return FilterResult(False, f"mean_word_length:{mwl:.2f}")

    return FilterResult(True, None)
