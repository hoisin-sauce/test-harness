from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## A reply that parses is not a plan: no more silent fallback to task.json

`ls2-selfplan-v1` reported `plan_valid: False` and `plan_fallback: True`, which
means the runner used the **scripted** phases. That is the one outcome the
objective forbids, so the cause matters:

    plan_errors: ['plan has 0 phases, need >= 3', ...]
    raw plan head: '{"task": "Create whack26/research/retry.py with ...'

The model echoed the task instead of emitting phases. The old code only retried
when the JSON was *unparsable*; `{"task": ...}` parses fine, so it went straight
to the fallback.

Now the plan is validated for shape, and a shape failure gets one strict retry
that restates the exact object:

    plan_ok(): isinstance(p, dict) and isinstance(p["phases"], list) and len >= 3

    "Your previous reply was not a plan. It must have a \"phases\" array with at
     least 3 objects. Reply with ONLY this shape: {...}"

Verified with a stubbed server whose first reply is `{"task": "x"}` and second is
a valid three-phase plan:

    plan_error: None
    fallback: None
    phases in plan: 3
    planner calls: 2

If the retry also fails, `plan_fallback` is still set, so a run that used
task.json can never be mistaken for a model-driven one.
"""
p.write_text(s, encoding="utf-8")
print("recorded the plan-shape retry")
