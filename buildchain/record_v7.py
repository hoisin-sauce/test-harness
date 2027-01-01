from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += '''

## v7: all phase gates green, hidden failure moved (2026-12-14)

Fixes that made this run work: executor calls through `/completion` with a `{`
prefill (the chat template on a mid-file user turn produced empty content), act
cap 6,000, and a **salvage parser** that recovers complete `{path,find,replace}`
objects from a truncated JSON response.

| stage | prompt_n | predicted_n | result |
|---|---:|---:|---|
| planner plan-phases | 220 | 265 | **plan_valid: true**, 4 phases |
| phase1 survey | 7,136 | 2,400 | full prefix once |
| phase1 act | 322 | 6,000 | **5 edits applied**, gate **exit 0** (84 passed) |
| phase2 survey | 199 | 2,400 | cached |
| phase2 act | 255 | 6,000 | 1 edit applied, 3 rejected (`find occurs 0x`), gate **exit 0** |
| phase3 act | 269 | 6,000 | 4 rejected (`0x`), gate **exit 0** |
| phase4 act | ~250 | 6,000 | 10 rejected (`0x`), gate **exit 0** |
| final visible | — | — | 1 failed: `test_offline_cache_returns_stale_rows` (regression) |
| final hidden | — | — | 1 failed: `test_prefix_invalidation_scope` |

Progress this run:

- the executor applied real edits across phases and **every phase gate passed**;
- the hidden failure **moved** from `schema_bump_misses_old_entries` (schema
  isolation) to `prefix_invalidation_scope` — i.e. the visible isolation test
  worked and the model now namespaces inside `get`/`put`;
- the cache stayed intact: 7,136 once, then 199–322 per call.

Two harness defects are now precisely identified and are the next fixes:

1. **Stale anchors.** The cached prefix is built once, so after phase 1 the
   model still sees the *old* file text and emits `find` strings that no longer
   exist (`find occurs 0x` in phases 2–4). Fix: append the **current** contents
   of the phase's files to the act suffix (keeps the cache; the suffix is what
   changes anyway).
2. **The per-phase gate is too narrow.** It runs only the task's own tests
   (`-k ls_`), so phase 1 could break `test_offline_cache_returns_stale_rows`
   without any phase noticing; it surfaced only in the final full suite. Fix:
   run the affected existing tests (cache/base/pipeline) in the phase gate, and
   let the repair pass fire on visible regressions too, not just hidden ones.

'''
p.write_text(s, encoding="utf-8")
print("v7 results recorded")
