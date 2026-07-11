# earningsdesk

Real-time earnings call copilot: material items on a trading desk within
seconds of being spoken, with a hard "no ungrounded numbers" invariant.

## Quickstart

```bash
pip install pydantic fastapi uvicorn anthropic hypothesis pytest
python -m pytest tests -q            # 16 tests: Hypothesis properties + golden e2e
python evals/run_evals.py            # eval table + fault-injection self-checks
uvicorn earningsdesk.server:app --app-dir src --port 8000
# open http://localhost:8000 — replays the fixture call at 8x
```

No API key -> deterministic mock (golden replay).
`ANTHROPIC_API_KEY=... REPLAY_SPEED=1` -> live claude-haiku-4-5 extraction.

See DESIGN.md for hypothesis, kill criterion, invariants, eval results,
and the adversarial review log. Transcript fixture is a fictional
company (Nimbra Semiconductor) so golden labels are fully controlled.
