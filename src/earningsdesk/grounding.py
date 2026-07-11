"""Numeric grounding: the core anti-hallucination invariant.

INVARIANT: every NumericClaim in an Extraction must be groundable in the
source chunk's text. A claim is grounded iff every numeric token in its
value_text also appears (after normalization) in the chunk.

Normalization is deliberately conservative (v1):
  - strip currency symbols, commas, and unit words (billion/million/bps/%)
  - "$2.53 billion" -> {"2.53"}; "57.8%" -> {"57.8"}; "1,200" -> {"1200"}
  - scale words are NOT converted ("2.53 billion" != "2530 million").
    Cross-scale matching is a documented v1 limitation; a failed ground
    check demotes the claim rather than inventing an equivalence.

Pure functions only. No I/O.
"""
from __future__ import annotations

import re

from .schemas import Extraction

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def normalize_number_token(value_text: str) -> list[str]:
    """Extract normalized numeric tokens from a value string.

    "1,200.5" is de-comma'd before matching so it yields "1200.5",
    not ["1", "200.5"].
    """
    cleaned = value_text.replace(",", "")
    toks = []
    for m in _NUM_RE.finditer(cleaned):
        tok = m.group(0)
        # canonicalize: strip trailing ".0" style zeros without float round-trip
        if "." in tok:
            tok = tok.rstrip("0").rstrip(".")
        toks.append(tok)
    return toks


def chunk_number_set(chunk_text: str) -> set[str]:
    return set(normalize_number_token(chunk_text))


def is_grounded(extraction: Extraction, chunk_text: str) -> bool:
    """True iff every numeric token of every claim appears in the chunk."""
    available = chunk_number_set(chunk_text)
    for claim in extraction.numeric_claims:
        toks = normalize_number_token(claim.value_text)
        if not toks:
            # a numeric claim with no parseable number is ungrounded by definition
            return False
        if any(t not in available for t in toks):
            return False
    return True
