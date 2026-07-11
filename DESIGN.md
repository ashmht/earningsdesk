# earningsdesk — DESIGN

Real-time earnings call copilot for traders. Streams a call transcript
through an LLM extraction pipeline and surfaces material items (guidance
changes, consensus surprises, tone shifts, risk disclosures, capital
returns) on a live desk, seconds after they are spoken.

## Product hypothesis

Traders act inside the first minutes of an earnings call; every existing
summarization tool is post-hoc. If material items appear on the desk
within ~2s of being spoken, with numbers a trader can trust verbatim,
the tool has standalone value during the live window.

**Kill criterion.** Replay demo to 10 active traders. If fewer than 3 say
they would keep it open during their next live call, kill the product
direction and keep the pipeline as infrastructure. Secondary kill: if
live-model hallucination *survival* rate cannot be held at 0 with recall
>= 0.8 on the golden set, the trust story fails and the product dies.

## Architecture (FCIS)

```
ASR segments -> [Desk shell] -> rolling chunk (window=3, section-scoped)
                    |               (core.rolling window, pure)
                    v
              LLM extract (fast path: claude-haiku-4-5)
                    |   strict JSON -> pydantic parse (1 retry, then skip)
                    v
              grounding check (pure)   <- hard invariant, see G1
                    v
              dedupe + score (pure)    <- one card per (type, subject)
                    v
              SSE -> dashboard (transcript tape + priority flag rail)
```

Functional core: `core.py`, `grounding.py`, `schemas.py` — no I/O, no
clocks. Imperative shell: `pipeline.py`, `server.py` — owns state,
timing, retries. All model output crosses exactly one typed boundary
(`llm.parse_batch`).

## Invariants (each property-tested with Hypothesis)

- **G1 No ungrounded numbers.** Every numeric token in every claim must
  appear (normalized) in the source chunk, or the extraction is dropped
  before the desk. Fuzzed with fabricated numbers; zero survivals.
- **C1** Chunker: one chunk per segment, window bounded, order preserved,
  never crosses a PREPARED/QA section boundary.
- **D1/D2** Flag merge is idempotent and arrival-order insensitive.
- **S1** Priority score strictly monotonic in confidence; repeat
  sightings may upgrade but never demote a flag (review finding B2).

Grounding normalization (v1, deliberately conservative): strip currency,
commas, unit words; no cross-scale equivalence ("2.53 billion" != "2530
million") — a failed check demotes rather than invents an equivalence.

## Latency budget

| Stage | Budget | Measured (16-segment replay) |
|---|---|---|
| chunk + parse + ground + dedupe + score | < 5 ms | p50 21 us, p99 88 us |
| fast-path LLM (haiku, ~150-token chunk) | < 1.2 s p50 | model-dependent |
| SSE push | < 50 ms | LAN-negligible |
| **spoken -> on desk** | **< 2 s p50** | dominated by LLM term |

## Eval results (deterministic mock, fault-injection validated)

`python evals/run_evals.py`

| mode | P | R | F1 | halluc blocked / survived | retries / failures |
|---|---|---|---|---|---|
| clean | 1.0 | 1.0 | 1.0 | 0 / 0 | 0 / 0 |
| drop | 1.0 | 0.625 | 0.769 | 0 / 0 | 0 / 0 |
| hallucinate | 1.0 | 0.375 | 0.545 | 5 / **0** | 0 / 0 |
| malformed | 1.0 | 1.0 | 1.0 | 0 / 0 | 5 / **0** |

The harness is mutation-tested: each injected fault class must move its
metric or the run fails (`harness self-checks`). `--live` appends a real
claude-haiku-4-5 row against the same golden labels.

Note: `hallucinate` recall drops because grounding rejects the whole
poisoned extraction — the designed fail-closed tradeoff: losing a flag
is recoverable; showing a fabricated number to a trader is not.

## Adversarial review log

Pass 1 (post first green suite): **B1** O(n^2) chunk rebuild per segment
-> O(1) rolling buffer. **B2** repeat sighting could demote score ->
max() upgrade-only. **B3** value-inclusive identity duplicated cards per
subject -> identity = (type, subject). **B4** score-only upgrades not
emitted -> score-aware change detection.

Pass 2 (post first eval run): **E1** time-to-flag metric vacuous by
construction (transcript-time minus itself) -> wall-clock e2e per
segment. **E2** hallucinate mode poisoned every batch, metrics
uninformative -> alternating injection. **E3** integrity meter updated
only at call end -> per-segment stats event. **E4** dead imports.

8 findings, 2 passes, all fixed with regression coverage.

## Known v1 limitations

- No real ASR: replay harness stands in for streaming transcription.
- Cross-scale grounding ("$0.5B" vs "$500 million") fails closed.
- Consensus/prior-guidance deltas are prompt-context driven, not
  deterministically diffed.
- p99 on 16 samples is effectively max; needs longer calls to be a p99.

## Roadmap ladder

1. **ASR ingress**: plug streaming transcription (whisper/deepgram-style)
   behind the Segment contract; measure true spoken->desk latency.
2. **Slow path**: per-section sonnet synthesis (rolling call summary +
   cross-chunk contradictions, e.g. guidance raise then Q&A walk-back).
3. **Deterministic deltas**: parse guidance/consensus into typed values;
   compute surprise in bps/percent in code, not in the prompt.
4. **Fine-tuned fast path**: distill haiku extractions into a small local
   model using the golden format (fixtures are language-neutral JSON for
   exactly this).
