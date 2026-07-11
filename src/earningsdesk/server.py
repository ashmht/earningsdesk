"""Replay harness + SSE server.

Replays the fixture call at `speed`x real time through the Desk and
streams transcript segments and flags to the dashboard over SSE.

Model selection:
  ANTHROPIC_API_KEY set   -> live extraction on claude-haiku-4-5
  otherwise               -> deterministic mock (golden replay)

Run:  uvicorn earningsdesk.server:app --port 8000   then open /
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse

from .llm import AnthropicClient, MockLLMClient
from .pipeline import Desk
from .schemas import Segment

ROOT = Path(__file__).resolve().parents[2]
SPEED = float(os.environ.get("REPLAY_SPEED", "8"))

app = FastAPI(title="earningsdesk")


def load_fixture() -> tuple[list[Segment], str]:
    doc = json.loads((ROOT / "data" / "transcript_q3.json").read_text())
    ctx = (ROOT / "data" / "context.json").read_text()
    return [Segment(**s) for s in doc["segments"]], ctx


def make_desk(context: str) -> Desk:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return Desk(llm=AnthropicClient(), context=context)
    return Desk(
        llm=MockLLMClient(str(ROOT / "data" / "golden" / "golden_extractions.json")),
        context=context,
    )


async def replay_events() -> AsyncIterator[str]:
    segments, ctx = load_fixture()
    desk = make_desk(ctx)
    prev_ms = 0
    for seg in segments:
        await asyncio.sleep(max(seg.t_ms - prev_ms, 0) / 1000.0 / SPEED)
        prev_ms = seg.t_ms
        yield f"event: segment\ndata: {seg.model_dump_json()}\n\n"
        # LLM call is blocking; keep the event loop responsive
        changed = await asyncio.to_thread(desk.on_segment, seg)
        for f in changed:
            yield f"event: flag\ndata: {f.model_dump_json()}\n\n"
        stats = {"ungrounded_dropped": desk.stats.ungrounded_dropped,
                 "chunks": desk.stats.chunks}
        yield f"event: stats\ndata: {json.dumps(stats)}\n\n"
    summary = {
        "flags": len(desk.flags),
        "chunks": desk.stats.chunks,
        "ungrounded_dropped": desk.stats.ungrounded_dropped,
        "parse_failures": desk.stats.parse_failures,
    }
    yield f"event: done\ndata: {json.dumps(summary)}\n\n"


@app.get("/events")
async def events() -> StreamingResponse:
    return StreamingResponse(replay_events(), media_type="text/event-stream")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html")
