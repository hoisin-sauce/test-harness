from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += '''

## v10/v11: all harness defects fixed; one model contract still unmet (2026-12-14)

Fixes that landed:

- **per-phase prefix rebuild** — the cached snapshot is re-read at the start of
  each phase, so survey and act share a *fresh* prefix (no stale anchors);
- **in-phase rejection retry** — rejected edits are fed back with the exact
  `find occurs 0x` reason and the model retries inside the same phase;
- **fixture lock fix** — the LS3 tests close the sqlite cache in `finally`, so a
  failing assertion is no longer masked by a Windows `PermissionError` during
  temp-dir cleanup (my fixture bug, not the model's).

v10/v11 evidence: `plan_valid: true`; every phase applied edits
(5, 5, 4, 3) plus 1–3 salvaged by the retry; per-phase gates now report the
*real* failure (`1 failed, 2 passed`) instead of a lock error.

The remaining failure is a specific, visible contract:

```
FAILED tests/test_ls_visible_test_ls3_api.py::test_prefix_invalidation_removes_source_rows
AssertionError: rows whose source matches the prefix must be removed
assert CachedResponse(key='v1:62d4...', source='arxiv', ...) is None
```

The model's `invalidate(prefix)` matches the namespaced *key* prefix
(`v1:arxiv...`) which is a hash and never matches; the test states it must match
the stored `source` column. The model has the contract in front of it and still
implements the wrong one.

Next harness improvement (clear): run the **phase gate result** back into the
same phase, not just anchor rejections — i.e. if the phase gate fails, feed the
assertion line to the executor and let it repair before moving on. The repair
pass already does this at the end; moving it per-phase is the missing loop.
'''
p.write_text(s, encoding="utf-8")
print("v10/v11 recorded")
