from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += '''

## Validation status (measured 2026-12-13)

| Task | red (pristine) | reference (solved) | evidence file |
|---|---|---|---|
| LS1 registry | **FAIL** (exit 1) | **PASS**: 1,415 passed + hidden 1,420 passed | `results/ls1_red.json`, `results/ls1_reference.json` |
| LS2 retry policy | **FAIL** (exit 1) | reference not yet written | `results/ls2_red.json` |
| LS3 cache schema | **FAIL** (exit 1) | reference not yet written | `results/ls3_red.json` |

LS1 is validated end-to-end: the hidden invariant tests fail on the pristine
tree (no registry module), and the reference implementation — registry module,
13 adapter registrations, `base` deriving `PAPER_SOURCES`/`DATASET_SOURCES`,
`pipeline.source_catalog()` — passes the entire existing suite **and** the five
hidden cross-file tests. That also confirms the task is well-posed rather than
merely unsatisfiable.

The reference run exposed a real design constraint worth keeping: the registry's
kind table must match `record_kind()` (`wikipedia`/`websearch` are `"web"`, not
`"meta"`). A task like this catches that class of cross-file disagreement, which
the T20/T240 tasks cannot.

### Reference outlines for LS2 / LS3 (next)

LS2: `retry.py` with `RetryPolicy(attempts, backoff, retry_statuses)`,
`DEFAULT_RETRY = (3, (0,0,0), {429,500,502,503,504})`,
`SOURCE_RETRY = {"websearch": RetryPolicy(2, ...)}`, `policy_for(source)`,
`with_retry(fn, *, source, sleep)`; shadow `base.request_with_retries` so the
attempt count and status set come from `policy_for(source)`; append
`RETRY_COUNTS`/`record_retry`/`retry_counts` to `metrics.py`.

LS3: extend `ResearchCache.__init__` with `schema="v1"`; namespace `cache_key`
inputs (or the stored `dataset_id`) with the schema; honour `ttl_seconds` on
read; add `invalidate(prefix=None)` deleting matching keys; pass the schema from
`pipeline` so a bump misses old rows.

Both hidden fixture sets already express these invariants and currently fail
(red), so completing the references is mechanical and the gates are in place.
'''
p.write_text(s, encoding="utf-8")
print("validation status added")
