"""Typed contracts for the earningsdesk pipeline.

Design rule: every value that crosses a boundary (LLM -> pipeline,
pipeline -> dashboard) is validated through these models. Raw dicts
never travel.
"""
from __future__ import annotations

import hashlib
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Speaker(str, Enum):
    CEO = "CEO"
    CFO = "CFO"
    ANALYST = "ANALYST"
    OPERATOR = "OPERATOR"


class Section(str, Enum):
    PREPARED = "PREPARED"
    QA = "QA"


class Segment(BaseModel):
    """One ASR utterance: the atomic unit arriving from transcription."""

    segment_id: str
    t_ms: int = Field(ge=0, description="ms since call start when segment completed")
    speaker: Speaker
    section: Section
    text: str

    @field_validator("text")
    @classmethod
    def non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("segment text must be non-empty")
        return v


class Chunk(BaseModel):
    """Rolling window of segments sent to the fast-path model."""

    chunk_id: str
    segment_ids: list[str]
    t_start_ms: int
    t_end_ms: int
    section: Section
    text: str


class FlagType(str, Enum):
    GUIDANCE_CHANGE = "GUIDANCE_CHANGE"
    CONSENSUS_SURPRISE = "CONSENSUS_SURPRISE"
    CAPITAL_RETURN = "CAPITAL_RETURN"
    TONE_SHIFT = "TONE_SHIFT"
    RISK_DISCLOSURE = "RISK_DISCLOSURE"


class Direction(str, Enum):
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"
    NEUTRAL = "NEUTRAL"


class NumericClaim(BaseModel):
    """A number the model asserts. Must be groundable in the source chunk."""

    label: str  # e.g. "Q4 revenue guidance"
    value_text: str  # verbatim-style value, e.g. "$2.65 billion"


class Extraction(BaseModel):
    """Structured output the LLM must return for one chunk."""

    chunk_id: str
    flag_type: FlagType
    subject: str  # stable key, e.g. "q4_revenue_guidance"
    direction: Direction
    summary: str  # one line for the dashboard
    quote: str  # supporting span from the chunk
    numeric_claims: list[NumericClaim] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class ExtractionBatch(BaseModel):
    """Top-level JSON the model returns: zero or more extractions."""

    extractions: list[Extraction] = Field(default_factory=list)


class Flag(BaseModel):
    """A deduplicated, grounded, scored item shown on the desk."""

    flag_id: str  # content hash: type + subject + normalized values
    flag_type: FlagType
    subject: str
    direction: Direction
    summary: str
    quote: str
    numeric_claims: list[NumericClaim]
    confidence: float
    score: float
    first_seen_ms: int
    chunk_id: str
    grounded: bool

    @staticmethod
    def identity(flag_type: FlagType, subject: str) -> str:
        """One desk card per (type, subject). Numeric values live in the
        payload, so a later restatement of the same item updates the card
        instead of spawning a duplicate (review finding B3)."""
        raw = f"{flag_type.value}|{subject.strip().lower()}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


class GuidanceItem(BaseModel):
    """Company guidance as stated in a given quarter (baseline fixture)."""

    metric: str  # e.g. "q4_revenue"
    value_text: str
    low: Optional[float] = None
    high: Optional[float] = None
    unit: str = "usd_billions"


class ConsensusEstimate(BaseModel):
    metric: str
    value: float
    unit: str
