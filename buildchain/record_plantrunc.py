from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## The plan was valid but truncated at the token cap

`ls2-selfplan-v2` still reported `plan_valid: False`, but the raw reply shows the
opposite of a bad plan:

    {
      "phases": [
        { "id": 1, "goal": "Define RetryPolicy, DEFAULT_RETRY, SOURCE_RETRY, policy_for",
          "files": ["whack26/research/retry.py"], "depends_on": [] },
        ...

`predicted_n = 1400`: the plan hit `n_plan` and was cut mid-object, so `json_obj`
returned None and the runner fell back to task.json again. Three separate plan
defects have now been hit in a row - unparsable, wrong shape, and truncation -
each with a different fix:

1. **budget**: plan calls use `max(n_plan, 2000)` instead of 1400;
2. **lenient parse**: `json_obj_lenient()` closes the open arrays/objects at the
   last complete value, so a truncated plan still yields its finished phases;
3. **terse retry**: if the shape is still wrong, the retry asks for goals of at
   most 6 words and at most 2 files.

Verified on a real truncated plan (`json_obj` -> None):

    lenient -> dict phases: 3
    goals: ['Define RetryPolicy', 'Add with_retry', 'Wire base']

and on a stubbed full run:

    plan_error: None | fallback: None | phases: 3
"""
p.write_text(s, encoding="utf-8")
print("recorded the plan truncation fix")
