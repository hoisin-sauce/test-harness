from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## Self-written regression tests, and the gate runs while the model thinks

### Agent-written tests (`write_agent_tests`)

After the act of each phase the executor is asked for one pytest file:

    tests/test_agent_phase<N>.py   (1-3 plain tests, tmp_path only)

The reply goes through `apply_edits`, so the syntax, duplicate-def and doc
guards all apply. Then two runs decide whether the tests are worth keeping:

| check | expected | if it fails |
|---|---|---|
| pytest on the current workspace | pass | recorded `passed_now: false` |
| pytest on the untouched snapshot (`<ws>-base`) | **fail** | tests are vacuous, file deleted, `vacuous: true` |

The baseline snapshot is taken at the start of `run()` before any edit. A test
that passes on both the old and the new code proves nothing, so it does not
survive. A test that fails on the old code and passes on the new one stays in
`tests/` and is therefore re-run by every later gate - that is the regression
guard.

Verified both ways against a stubbed server:

    trivial test (assert True)  -> passed_now True,  failed_on_baseline False -> vacuous, deleted
    test importing newfn()      -> passed_now True,  failed_on_baseline True  -> kept

### Time: the gate runs on a snapshot while the model writes the tests

`run()` now copies the workspace to `<ws>-gate`, starts the gate there on a
worker thread, and uses the wait to ask the model for the tests. The gate is
unaffected by edits made during the wait because it reads the snapshot, and the
test validation runs after it returns.

Cost of the extra turn (~500-1200 tokens) is hidden behind the gate, which is
5-85 s; the two validation runs are 1-3 s each.

### Time: phase gates are targeted for tasks without `phase_tests`

`auto_targets` picks the task's visible test plus any test file that imports one
of its `required_files` modules, skipping modules imported by more than 8 test
files (e.g. `base`) because they would drag in the whole suite. The final gate
still runs everything.

    ls2 -> tests/test_ls_visible_test_ls2_api.py, test_research_metrics_enrichment.py,
           test_research_metrics_plumbing.py          (was: the whole 800-test suite, ~85 s)
    ls1 -> 9 test files                                 (was: the whole suite)

ls3 already had `phase_tests`, so it was unaffected.
"""
p.write_text(s, encoding="utf-8")
print("recorded agent tests + snapshot gate + auto targets")
