"""Imperative shell: segment stream -> chunks -> LLM -> grounded flags.

FCIS: this module owns state (rolling buffer, seen subjects, flag store,
retries) and timing; all decisions live in pure modules it calls.

Retry policy: one retry on unparseable model output, then the chunk is
recorded as a parse_failure and skipped. Never crash the live desk.

overhead_us measures everything the pipeline does per segment EXCEPT the
LLM call itself: chunk assembly + parse + grounding + dedupe + scoring.
Budget: < 5ms p_max (LLM latency is the dominant, budgeted-separately term).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .core import build_chunk, merge_flags, to_flag
from .grounding import is_grounded
from .llm import LLMClient, parse_batch
from .schemas import Flag, Segment


@dataclass
class PipelineStats:
    chunks: int = 0
    parse_failures: int = 0
    retries: int = 0
    ungrounded_dropped: int = 0
    overhead_us: list[float] = field(default_factory=list)


@dataclass
class Desk:
    """Live state of one earnings call."""

    llm: LLMClient
    context: str
    window: int = 3
    flags: dict[str, Flag] = field(default_factory=dict)
    seen_subjects: set[str] = field(default_factory=set)
    stats: PipelineStats = field(default_factory=PipelineStats)
    _buf: list[Segment] = field(default_factory=list)  # B1: O(1) rolling buffer

    def on_segment(self, seg: Segment) -> list[Flag]:
        """Feed one ASR segment; returns newly surfaced/upgraded flags."""
        t0 = time.perf_counter()
        if self._buf and self._buf[-1].section != seg.section:
            self._buf.clear()  # window never crosses a section boundary
        self._buf.append(seg)
        if len(self._buf) > self.window:
            self._buf = self._buf[-self.window:]
        chunk = build_chunk(list(self._buf))
        pre_us = (time.perf_counter() - t0) * 1e6
        self.stats.chunks += 1

        raw = self.llm.extract(chunk.chunk_id, chunk.text, self.context)
        batch = parse_batch(raw)
        if batch is None:
            self.stats.retries += 1
            raw = self.llm.extract(chunk.chunk_id, chunk.text, self.context)
            batch = parse_batch(raw)
            if batch is None:
                self.stats.parse_failures += 1
                self.stats.overhead_us.append(pre_us)
                return []

        t1 = time.perf_counter()
        incoming: list[Flag] = []
        for ex in batch.extractions:
            grounded = is_grounded(ex, chunk.text)
            if ex.numeric_claims and not grounded:
                self.stats.ungrounded_dropped += 1
                continue  # hard invariant: no ungrounded numbers reach the desk
            novel = ex.subject not in self.seen_subjects
            self.seen_subjects.add(ex.subject)
            incoming.append(to_flag(ex, chunk.t_end_ms, grounded, novel))

        before = dict(self.flags)
        merged = merge_flags(self.flags, incoming)
        changed = [
            f for k, f in merged.items()
            if k not in before or f.score != before[k].score  # B4: score-aware
            or f.confidence != before[k].confidence
        ]
        self.flags = merged
        self.stats.overhead_us.append(pre_us + (time.perf_counter() - t1) * 1e6)
        return sorted(changed, key=lambda f: -f.score)
