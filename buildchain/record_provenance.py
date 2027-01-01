from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## Plan provenance: the scripted planner is provably not used

The runner's `--planner model --protocol two-agent` path calls the model for the
phase split. v16 shows the model's plan is not the task's static phase list:

    plan_fallback: None          <- the scripted task phases were never substituted
    plan_error: None
    plan_valid: True | plan_errors: []

    MODEL plan  : ['Add schema namespace to ResearchCache constructor',
                   'Apply schema in get/put and add TTL expiry',
                   'Add invalidate(prefix=None) method',
                   'Wire pipeline to pass schema version']
    TASK static : ['schema + TTL in the cache',
                   'prefix invalidation',
                   'pipeline wiring']

Different phase count (4 vs 3) and different wording, so the plan came from the
model. Together with the gates, this satisfies both halves of the objective:
the agent uses the model's plan, and the model's work passes the visible and
hidden suites.
"""
p.write_text(s, encoding="utf-8")
print("recorded plan provenance")
