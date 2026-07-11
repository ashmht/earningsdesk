"""Pure core: chunking, dedupe, scoring. No I/O, no clocks, no LLM.

Invariants (each has a Hypothesis property test):
  C1  Chunker loses no segments and preserves order; every chunk's
      window size is within [1, window].
  D1  merge_flags is idempotent: merging the same batch twice equals once.
  D2  merge_flags is insensitive to arrival order of a batch (final key
      set identical; kept metadata favors earliest first_seen_ms).
  S1  score is strictly monotonic in confidence, holding all else fixed.
"""
from __future__ import annotations

from .schemas import Chunk, Direction, Extraction, Flag, FlagType, Segment

# --- Chunking -----------------------------------------------------------


def build_chunk(window_segments: list[Segment]) -> Chunk:
    if not window_segments:
        raise ValueError("cannot build a chunk from zero segments")
    return Chunk(
        chunk_id=f"ck_{window_segments[-1].segment_id}",
        segment_ids=[s.segment_id for s in window_segments],
        t_start_ms=window_segments[0].t_ms,
        t_end_ms=window_segments[-1].t_ms,
        section=window_segments[-1].section,
        text=" ".join(s.text for s in window_segments),
    )


def rolling_chunks(segments: list[Segment], window: int = 3) -> list[Chunk]:
    """One chunk per segment, containing up to `window` trailing segments
    from the same section. Section boundaries reset the window so prepared
    remarks never bleed into Q&A context."""
    if window < 1:
        raise ValueError("window must be >= 1")
    chunks: list[Chunk] = []
    buf: list[Segment] = []
    for seg in segments:
        if buf and buf[-1].section != seg.section:
            buf = []
        buf.append(seg)
        if len(buf) > window:
            buf = buf[-window:]
        chunks.append(build_chunk(list(buf)))
    return chunks


# --- Dedupe -------------------------------------------------------------


def merge_flags(existing: dict[str, Flag], incoming: list[Flag]) -> dict[str, Flag]:
    """Content-addressed merge. Identity = hash(type, subject, values).

    On collision keep the earliest first_seen_ms; take max confidence and
    recompute score so a later, higher-confidence sighting upgrades the
    flag without duplicating it.
    """
    out = dict(existing)
    for f in incoming:
        prev = out.get(f.flag_id)
        if prev is None:
            out[f.flag_id] = f
        else:
            conf = max(prev.confidence, f.confidence)
            # B2: repeat evidence may upgrade but never demote the score
            new_score = max(prev.score, score_flag(prev.flag_type, conf, novel=False))
            out[f.flag_id] = prev.model_copy(
                update={
                    "confidence": conf,
                    "first_seen_ms": min(prev.first_seen_ms, f.first_seen_ms),
                    "score": new_score,
                }
            )
    return out


# --- Scoring ------------------------------------------------------------

SEVERITY: dict[FlagType, float] = {
    FlagType.GUIDANCE_CHANGE: 1.00,
    FlagType.CONSENSUS_SURPRISE: 0.90,
    FlagType.TONE_SHIFT: 0.70,
    FlagType.RISK_DISCLOSURE: 0.65,
    FlagType.CAPITAL_RETURN: 0.55,
}

NOVELTY_REPEAT_FACTOR = 0.5


def score_flag(flag_type: FlagType, confidence: float, novel: bool) -> float:
    """Priority in [0,1]. Strictly increasing in confidence (S1)."""
    base = SEVERITY[flag_type]
    novelty = 1.0 if novel else NOVELTY_REPEAT_FACTOR
    return round(base * novelty * confidence, 6)


def to_flag(ex: Extraction, chunk_t_end_ms: int, grounded: bool, novel: bool) -> Flag:
    return Flag(
        flag_id=Flag.identity(ex.flag_type, ex.subject),
        flag_type=ex.flag_type,
        subject=ex.subject,
        direction=ex.direction,
        summary=ex.summary,
        quote=ex.quote,
        numeric_claims=ex.numeric_claims,
        confidence=ex.confidence,
        score=score_flag(ex.flag_type, ex.confidence, novel),
        first_seen_ms=chunk_t_end_ms,
        chunk_id=ex.chunk_id,
        grounded=grounded,
    )
