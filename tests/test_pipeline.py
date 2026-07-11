"""End-to-end: replayed transcript through Desk with the mock LLM."""
import json
from pathlib import Path

import pytest

from earningsdesk.llm import MockLLMClient
from earningsdesk.pipeline import Desk
from earningsdesk.schemas import FlagType, Segment

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data" / "golden" / "golden_extractions.json"
TRANSCRIPT = ROOT / "data" / "transcript_q3.json"


def load_segments() -> list[Segment]:
    doc = json.loads(TRANSCRIPT.read_text())
    return [Segment(**s) for s in doc["segments"]]


def run_desk(mode: str) -> Desk:
    desk = Desk(llm=MockLLMClient(str(GOLDEN), mode=mode), context="test")
    for seg in load_segments():
        desk.on_segment(seg)
    return desk


def test_clean_run_surfaces_all_golden_flags():
    desk = run_desk("clean")
    subjects = {f.subject for f in desk.flags.values()}
    assert subjects == {
        "q3_revenue", "q3_gross_margin", "q4_revenue_guidance",
        "q4_gross_margin_guidance", "buyback_authorization",
        "hyperscaler_inventory_digestion", "packaging_supply_constraint",
        "margin_recovery_pace",
    }
    assert desk.stats.parse_failures == 0
    assert desk.stats.ungrounded_dropped == 0
    assert all(f.grounded for f in desk.flags.values())


def test_flags_carry_correct_types_and_direction():
    desk = run_desk("clean")
    by_subject = {f.subject: f for f in desk.flags.values()}
    assert by_subject["q4_revenue_guidance"].flag_type == FlagType.GUIDANCE_CHANGE
    assert by_subject["q4_gross_margin_guidance"].direction.value == "NEGATIVE"
    assert by_subject["q3_revenue"].direction.value == "POSITIVE"


def test_guidance_outranks_tone_shift():
    desk = run_desk("clean")
    by_subject = {f.subject: f for f in desk.flags.values()}
    assert by_subject["q4_revenue_guidance"].score > by_subject["margin_recovery_pace"].score


def test_hallucinate_mode_is_blocked_by_grounding():
    desk = run_desk("hallucinate")
    assert desk.stats.ungrounded_dropped > 0
    for f in desk.flags.values():
        for c in f.numeric_claims:
            assert c.value_text != "73.9%"


def test_malformed_mode_never_crashes_and_counts_failures():
    desk = run_desk("malformed")
    assert desk.stats.retries > 0
    # retry hits the same deterministic fault on calls divisible by 4 only
    # when the retry call number is also divisible by 4; either way no crash
    assert desk.stats.chunks == 16


def test_drop_mode_reduces_recall():
    clean = run_desk("clean")
    dropped = run_desk("drop")
    assert len(dropped.flags) < len(clean.flags)


@pytest.mark.parametrize("mode", ["clean", "drop", "hallucinate", "malformed"])
def test_pipeline_overhead_under_budget(mode):
    desk = run_desk(mode)
    if desk.stats.overhead_us:
        p_max = max(desk.stats.overhead_us)
        assert p_max < 5_000, f"non-LLM overhead {p_max:.0f}us exceeds 5ms budget"
