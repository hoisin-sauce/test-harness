from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += '''

## Isolation contract made visible + repair pass (2026-12-13)

Changes after the first successful run (which failed the hidden schema test):

- a **visible** test now states the contract: `ResearchCache(schema="v1")` and
  `(schema="v2")` on the same DB must not see each other's rows, with the
  comment that namespacing lives in `get`/`put` (not only in `cache_key`);
- the task spec says the same in words;
- the harness gets a **planner retry** when the plan JSON is empty/unparsable,
  an **empty-edit retry** for a phase that emits no edits, and a **repair pass**
  that feeds the hidden failure message (test name + assertion, not the source)
  back to the executor for one more attempt.

Result of the next two runs:

| run | plan_valid | phase gates | final visible | hidden | note |
|---|---|---|---|---|---|
| v3 | **true** | phase 2 **exit 0** (83 passed) | **exit 0, 1,412 passed** | 1 failed (schema isolation) | applied 2 edits |
| v4 | false | none | exit 1 | exit 1 | planner/executor returned **empty content** |
| v5 (+repair) | false | none | exit 1 | exit 1 | same empty content; repair had no edits to apply |

The v4/v5 runs show the model servers returning zero tokens (no errors in either
server log, `predicted_n` at the cap but `content` empty). This is model
variance / prompt-shape sensitivity, not a harness exception: the same code path
in v3 produced a valid plan and applied edits. Diagnosing the empty completions
(most likely the chat template applied to a user message that begins mid-file —
worth trying `/completion` with an explicit assistant prefill, or a short user
preamble before the repo text) is the next step before another run.

So the harness is demonstrably *capable* of the loop — plan → survey → planner
answers → executor edits → gate, with a passing phase gate and a green full
suite — but a model-driven run with **green hidden invariants** has not yet been
recorded, and the visible isolation test that should enable it is in place for
the next attempt.
'''
p.write_text(s, encoding="utf-8")
print("v4/v5 findings recorded")
