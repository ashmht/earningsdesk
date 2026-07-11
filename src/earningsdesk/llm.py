"""Inference layer: model routing behind one protocol.

Fast path  (per chunk):   claude-haiku-4-5    -> ExtractionBatch JSON
Slow path  (per section): claude-sonnet-4-6   -> rolling synthesis

The pipeline depends only on LLMClient, so tests and evals run on
MockLLMClient with zero network. Fault injection modes exist to prove
the eval harness detects failure classes (mutation-testing the evals):

  clean        golden outputs verbatim
  drop         silently omits every 3rd chunk's extractions (recall harm)
  hallucinate  injects a numeric claim whose number is not in the chunk
  malformed    returns broken JSON on every 4th call (parser/retry path)
"""
from __future__ import annotations

import json
import os
from typing import Protocol

from pydantic import ValidationError

from .schemas import ExtractionBatch, NumericClaim

FAST_MODEL = "claude-haiku-4-5"
SLOW_MODEL = "claude-sonnet-4-6"

EXTRACTION_SYSTEM = """You are an earnings-call extraction engine for a trading desk.
Given a transcript chunk, return ONLY JSON matching this schema, no prose:
{"extractions":[{"chunk_id":str,"flag_type":"GUIDANCE_CHANGE|CONSENSUS_SURPRISE|CAPITAL_RETURN|TONE_SHIFT|RISK_DISCLOSURE",
"subject":snake_case_key,"direction":"POSITIVE|NEGATIVE|NEUTRAL","summary":one_line,
"quote":verbatim_span_from_chunk,"numeric_claims":[{"label":str,"value_text":verbatim_number_from_chunk}],
"confidence":0..1}]}
Rules: numbers in value_text MUST appear verbatim in the chunk. If nothing
material, return {"extractions":[]}. Never invent numbers."""


class LLMClient(Protocol):
    def extract(self, chunk_id: str, chunk_text: str, context: str) -> str:
        """Returns raw model text expected to parse as ExtractionBatch."""
        ...


def parse_batch(raw: str) -> ExtractionBatch | None:
    """Single place where model output crosses into typed land."""
    try:
        cleaned = raw.strip().removeprefix("```json").removesuffix("```").strip()
        return ExtractionBatch.model_validate(json.loads(cleaned))
    except (json.JSONDecodeError, ValidationError):
        return None


class AnthropicClient:
    """Real adapter. Requires ANTHROPIC_API_KEY at call time, not import."""

    def __init__(self, model: str = FAST_MODEL):
        self.model = model
        self._client = None

    def _lazy(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        return self._client

    def extract(self, chunk_id: str, chunk_text: str, context: str) -> str:
        resp = self._lazy().messages.create(
            model=self.model,
            max_tokens=1000,
            system=EXTRACTION_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": f"chunk_id: {chunk_id}\ncall context: {context}\n\nCHUNK:\n{chunk_text}",
                }
            ],
        )
        return "".join(b.text for b in resp.content if b.type == "text")


class MockLLMClient:
    """Deterministic: replays golden extractions keyed by chunk_id."""

    def __init__(self, golden_path: str, mode: str = "clean"):
        with open(golden_path) as f:
            self.golden: dict[str, dict] = json.load(f)
        assert mode in {"clean", "drop", "hallucinate", "malformed"}
        self.mode = mode
        self.calls = 0

    def extract(self, chunk_id: str, chunk_text: str, context: str) -> str:
        self.calls += 1
        batch = self.golden.get(chunk_id, {"extractions": []})
        if self.mode == "malformed" and self.calls % 4 == 0:
            return '{"extractions": [ BROKEN'
        if self.mode == "drop" and self.calls % 3 == 0:
            return '{"extractions": []}'
        if self.mode == "hallucinate" and batch["extractions"] and self.calls % 2 == 0:
            batch = json.loads(json.dumps(batch))  # deep copy
            batch["extractions"][0]["numeric_claims"].append(
                NumericClaim(label="phantom margin", value_text="73.9%").model_dump()
            )
        return json.dumps(batch)
