"""Eval harness for earningsdesk.

Measures, per LLM mode:
  precision / recall / F1 on (flag_type, subject) pairs vs golden labels
  hallucination survival rate: ungrounded numeric claims that REACH the desk
    (blocked ones are the system working; survivors are failures)
  time-to-flag: ms between a fact being spoken and its flag surfacing
  pipeline overhead percentiles (non-LLM stages)

Fault-injection modes exist to prove this harness detects each failure
class (mutation-testing the evals): `drop` must show recall < 1,
`hallucinate` must show blocked > 0 with survival = 0, `malformed`
must show retries > 0 with no crash.

Usage: python evals/run_evals.py            # mock modes (deterministic)
       ANTHROPIC_API_KEY=... python evals/run_evals.py --live   # + real model
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earningsdesk.llm import AnthropicClient, MockLLMClient  # noqa: E402
from earningsdesk.pipeline import Desk  # noqa: E402
from earningsdesk.schemas import Segment  # noqa: E402

GOLDEN = json.loads((ROOT / "data" / "golden" / "golden_extractions.json").read_text())
GOLDEN_KEYS = {
    (e["flag_type"], e["subject"])
    for batch in GOLDEN.values()
    for e in batch["extractions"]
}



def load_segments() -> list[Segment]:
    doc = json.loads((ROOT / "data" / "transcript_q3.json").read_text())
    return [Segment(**s) for s in doc["segments"]]


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(int(len(xs) * p), len(xs) - 1)]


def run_mode(name: str, desk: Desk) -> dict:
    import time as _time

    segments = load_segments()
    e2e_ms: list[float] = []  # wall-clock cost per segment: LLM + pipeline
    surfaced: dict[tuple, int] = {}
    for seg in segments:
        t0 = _time.perf_counter()
        changed = desk.on_segment(seg)
        e2e_ms.append((_time.perf_counter() - t0) * 1000)
        for f in changed:
            key = (f.flag_type.value, f.subject)
            if key not in surfaced:
                surfaced[key] = f.first_seen_ms
    # hallucination survival: any flag on the desk with a claim not grounded
    # in its own source chunk means grounding failed open
    survivors = 0
    for f in desk.flags.values():
        if f.numeric_claims and not f.grounded:
            survivors += 1
    tp = len(set(surfaced) & GOLDEN_KEYS)
    fp = len(set(surfaced) - GOLDEN_KEYS)
    fn = len(GOLDEN_KEYS - set(surfaced))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ov = desk.stats.overhead_us
    return {
        "mode": name,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "halluc_blocked": desk.stats.ungrounded_dropped,
        "halluc_survived": survivors,
        "parse_retries": desk.stats.retries,
        "parse_failures": desk.stats.parse_failures,
        "e2e_ms_p50": round(pct(e2e_ms, 0.50), 2),
        "e2e_ms_p95": round(pct(e2e_ms, 0.95), 2),
        "overhead_us_p50": round(pct(ov, 0.50), 1),
        "overhead_us_p99": round(pct(ov, 0.99), 1),
    }


def main() -> None:
    ctx = (ROOT / "data" / "context.json").read_text()
    golden_path = str(ROOT / "data" / "golden" / "golden_extractions.json")
    rows = [
        run_mode(m, Desk(llm=MockLLMClient(golden_path, mode=m), context=ctx))
        for m in ["clean", "drop", "hallucinate", "malformed"]
    ]
    if "--live" in sys.argv:
        rows.append(run_mode("live-haiku", Desk(llm=AnthropicClient(), context=ctx)))

    cols = list(rows[0].keys())
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    line = "  ".join(c.ljust(widths[c]) for c in cols)
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))

    # harness self-checks (fault injection must be detected)
    by = {r["mode"]: r for r in rows}
    assert by["clean"]["recall"] == 1.0 and by["clean"]["precision"] == 1.0
    assert by["drop"]["recall"] < 1.0, "drop mode must reduce recall"
    assert by["hallucinate"]["halluc_blocked"] > 0, "hallucinations must be blocked"
    assert 0 < by["hallucinate"]["recall"] < 1.0, "alternating injection: partial recall"
    assert by["hallucinate"]["halluc_survived"] == 0, "no hallucination may survive"
    assert by["malformed"]["parse_retries"] > 0, "malformed mode must trigger retries"
    print("\nharness self-checks: PASS (all fault classes detected)")


if __name__ == "__main__":
    main()
