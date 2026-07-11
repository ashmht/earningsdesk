"""Property tests for invariants C1, D1, D2, S1 and the grounding check."""
import string

from hypothesis import given, settings
from hypothesis import strategies as st

from earningsdesk.core import merge_flags, rolling_chunks, score_flag
from earningsdesk.grounding import is_grounded, normalize_number_token
from earningsdesk.schemas import (
    Direction, Extraction, Flag, FlagType, NumericClaim, Section, Segment, Speaker,
)

# --- strategies ----------------------------------------------------------

words = st.text(alphabet=string.ascii_lowercase + " ", min_size=1, max_size=40).filter(
    lambda s: s.strip()
)

segments = st.builds(
    lambda i, sec, txt: Segment(
        segment_id=f"s{i:03d}", t_ms=i * 1000, speaker=Speaker.CEO, section=sec, text=txt
    ),
    st.integers(0, 999),
    st.sampled_from(list(Section)),
    words,
)


def seg_list():
    return st.lists(segments, min_size=1, max_size=30, unique_by=lambda s: s.segment_id).map(
        lambda xs: sorted(xs, key=lambda s: s.t_ms)
    )


flag_types = st.sampled_from(list(FlagType))

flags = st.builds(
    lambda ft, subj, conf, t: Flag(
        flag_id=Flag.identity(ft, subj),
        flag_type=ft,
        subject=subj,
        direction=Direction.NEUTRAL,
        summary="x",
        quote="x",
        numeric_claims=[],
        confidence=conf,
        score=score_flag(ft, conf, novel=True),
        first_seen_ms=t,
        chunk_id="ck_x",
        grounded=True,
    ),
    flag_types,
    st.sampled_from(["rev", "margin", "guide", "buyback", "tone"]),
    st.floats(0.0, 1.0, allow_nan=False),
    st.integers(0, 10_000),
)


# --- C1: chunker loses nothing, ordered, bounded windows ------------------

@given(seg_list(), st.integers(1, 5))
@settings(max_examples=200)
def test_chunker_no_loss_and_bounded(segs, window):
    chunks = rolling_chunks(segs, window)
    assert len(chunks) == len(segs)  # one chunk per segment
    for i, ck in enumerate(chunks):
        assert 1 <= len(ck.segment_ids) <= window
        assert ck.segment_ids[-1] == segs[i].segment_id  # anchored on newest
        assert ck.t_start_ms <= ck.t_end_ms
        # window never crosses a section boundary
        sections = {s.section for s in segs if s.segment_id in set(ck.segment_ids)}
        assert sections == {ck.section}


# --- D1/D2: merge idempotent and arrival-order insensitive ----------------

@given(st.lists(flags, max_size=15))
@settings(max_examples=200)
def test_merge_idempotent(batch):
    once = merge_flags({}, batch)
    twice = merge_flags(once, batch)
    assert set(once) == set(twice)
    for k in once:
        assert once[k].confidence == twice[k].confidence
        assert once[k].first_seen_ms == twice[k].first_seen_ms


@given(st.lists(flags, max_size=15), st.randoms())
@settings(max_examples=200)
def test_merge_order_insensitive(batch, rnd):
    shuffled = list(batch)
    rnd.shuffle(shuffled)
    a = merge_flags({}, batch)
    b = merge_flags({}, shuffled)
    assert set(a) == set(b)
    for k in a:
        assert a[k].confidence == b[k].confidence
        assert a[k].first_seen_ms == b[k].first_seen_ms


# --- S1: score strictly monotonic in confidence ---------------------------

@given(flag_types, st.floats(0.01, 1.0), st.floats(0.001, 0.5), st.booleans())
@settings(max_examples=200)
def test_score_monotonic(ft, conf, delta, novel):
    lo = max(conf - delta, 0.0)
    if lo == conf:
        return
    assert score_flag(ft, conf, novel) > score_flag(ft, lo, novel)


# --- grounding: fabricated numbers always caught ---------------------------

@given(st.integers(0, 999), st.integers(1000, 9999))
@settings(max_examples=200)
def test_grounding_catches_fabricated_numbers(present, absent):
    text = f"revenue was {present} million this quarter"
    ok = Extraction(
        chunk_id="ck", flag_type=FlagType.CONSENSUS_SURPRISE, subject="rev",
        direction=Direction.POSITIVE, summary="s", quote="q",
        numeric_claims=[NumericClaim(label="rev", value_text=f"{present} million")],
        confidence=0.9,
    )
    bad = ok.model_copy(
        update={"numeric_claims": [NumericClaim(label="rev", value_text=f"{absent} million")]}
    )
    assert is_grounded(ok, text)
    assert not is_grounded(bad, text)


def test_normalization_examples():
    assert normalize_number_token("$2.53 billion") == ["2.53"]
    assert normalize_number_token("1,200.50") == ["1200.5"]
    assert normalize_number_token("57.8%") == ["57.8"]
    assert normalize_number_token("no numbers") == []
