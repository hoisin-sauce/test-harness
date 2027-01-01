from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += '''

## v8/v9: harness defects fixed; model edit quality is now the limit (2026-12-14)

Both measured defects were fixed:

1. **Fresh anchors** — the act suffix now carries the *current* file contents
   ("authoritative, use these exact strings"), so post-edit anchors no longer
   silently fail. Effect: v8's final visible suite went **green, 1,413 passed**
   (v7 had a regression in `test_offline_cache_returns_stale_rows`).
2. **Broader phase gate** — `phase_tests` runs the task's visible tests plus
   `tests/test_research_base.py`, and missing paths are skipped with a fallback
   to the whole suite; the repair pass now also fires on a *visible* failure.

| run | plan_valid | phase gates | final visible | hidden | notes |
|---|---|---|---|---|---|
| v8 | true | exit 4 (bad test paths) | **0 — 1,413 passed** | 1 failed | fresh-anchor fix worked |
| v9 | true | 1 failed (early, by design) | 1 failed | 1 failed | gate now catches failures in-phase |

Where it stands: the harness is mechanically complete — model planner, cached
prefix (7,136 → ~200–322 per call), survey/answer/act loop, per-phase gates,
salvage parser, repair pass. The remaining failures are **model edit quality**:
phase 1's edits do not satisfy the visible isolation/invalidation tests, and
phases 2–4 still reject anchors (`find occurs 0x`) even with fresh contents in
the suffix, because the cached prefix and the fresh block disagree and the model
sometimes anchors on the stale one.

Next fixes, in order of expected value:

- for the act call, build the prompt as fresh-contents-first (or rebuild the
  prefix per phase) so there is no stale copy to anchor against — accepting one
  cache miss per phase (~7K × 4 instead of 7K);
- if an edit is rejected, feed the failure (`find occurs 0x`) plus the nearest
  20 lines back to the model in the same phase instead of dropping the edit.
'''
p.write_text(s, encoding="utf-8")
print("v8/v9 recorded")
