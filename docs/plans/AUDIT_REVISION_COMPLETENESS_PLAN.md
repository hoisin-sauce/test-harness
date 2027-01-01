> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel runs. This page is a subsystem implementation plan, not the canonical onboarding or operating rules.

# Audit Revision Completeness Check Plan

Date: 2026-12-29
Scope: `Z:\ivy-harness\research\bench\whack-arch`

## 1. Goal and failure case

Ensure that accepted audit findings are not silently ignored by the revision
model.

Current gap observed on H1:

- Semantic verifier found `F1`:
  `test_pushes_beyond_capacity_never_exceed_and_no_mutation` expected
  `[98, 99, 100]` after `range(100)` (should be `[97, 98, 99]`).
- Revision returned patches for three other tests.
- Guard only verified proposed patches, so `F1` remained unpatched and the
  wrong assertion survived.
- The failure was correctly classified as `generation` origin (the failing test
  was not changed by audit), but the semantic finding was dropped without a
  patch and without being recorded as rejected.

## 2. Define "addressed" deterministically

In `harness/design/test_audit.py`, add a helper mapping accepted findings to
candidate patches:

```python
def _finding_coverage(findings, candidates):
    # candidate_targets = {c["name"] for c in candidates}
    # For each finding:
    #   named_tests = finding["test_names"]
    #   patched_tests = [n for n in named_tests if n in candidate_targets]
    #   if lens == "spec_true_breaks_tests":
    #       addressed = all(n in candidate_targets for n in named_tests)
    #   else:
    #       addressed = bool(patched_tests)
```

Rules:

- `spec_true_breaks_tests`: **every named test** must receive a candidate
  patch. This catches wrong or over-constrained tests such as H1's `F1`.
- `spec_violating_passes_tests`: **at least one named test** must receive a
  candidate patch. Many findings name several related tests while the fix
  belongs in one test; this avoids unnecessary rewrites.
- Structurally valid candidates count as covering the finding. If the guard
  later rejects that patch, record the finding as `unverified` (reported
  separately; no second retry loop).

Per-finding metadata shape:

```json
{
  "id": "F1",
  "lens": "spec_true_breaks_tests",
  "test_names": ["test_pushes_beyond_capacity_never_exceed_and_no_mutation"],
  "patched_tests": [],
  "addressed_by_revision": false,
  "addressed_by_guard": false
}
```

## 3. Add one bounded completeness retry

Flow in `run_test_audit()`:

1. Run semantic check + adversarial audit -> `kept` findings.
2. Run first revision call.
3. Run existing `prepare_patches(...)` and existing structural repair
   (`revision_repair_*`) if needed.
4. Compute `coverage = _finding_coverage(kept, candidates)` and
   `unaddressed = [f for f in kept if not coverage[f.id].addressed]`.
5. If `unaddressed` is non-empty and completeness is enabled:
   - Make **one** additional public-only revision call focused only on
     `unaddressed` findings.
   - New helper:

```python
def _revision_completeness_messages(
        spec, contract, invariants, tests, unaddressed_findings):
    ...
```

The prompt must:

- include only public spec/contract/invariants, the unaddressed findings, and
  their affected tests;
- explicitly list each unaddressed finding id and required test names;
- require a patch for every named test for `spec_true_breaks_tests` findings;
- preserve all existing test names and unrelated tests;
- return the same JSON patch schema.

6. Validate retry patches through the **same** `prepare_patches` pipeline:
   - allowed targets only tests named by the unaddressed findings;
   - AST/code-length/one-definition structural checks;
   - merge into existing candidates without overriding already-valid candidate
     names;
   - respect a combined candidate cap (e.g., 6-8) so the guard prompt remains
     bounded.
7. Recompute coverage after the retry.
8. Proceed to the existing guard:
   - guard precheck (spec authority for new raises, weakening/bound checks);
   - verifier with reasoning budget and required derivations;
   - apply only approved patches.
9. Compute final guarded coverage:
   - findings whose patch was guard-rejected are recorded as
     `revision_unverified_findings`;
   - findings never patched are recorded as
     `revision_unaddressed_findings`.

No second retry after guard rejection; one completeness retry only to avoid
loops and unbounded cost.

## 4. Configuration and fail-closed behavior

Add env flag in `harness/design/test_audit.py`:

```text
DESIGN_HELDOUT_TEST_AUDIT_REVISION_COMPLETENESS
```

- Default: **on**.
- `0`/`false`/`off`/`disabled`: legacy behavior; still compute coverage
  metadata but skip the retry call.

Fail-closed behavior:

- Retry call errors, invalid JSON, empty patches, or structurally invalid
  patches are recorded; original tests stay unchanged for missing findings.
- No evaluation/baseline/gold feedback is ever included.
- All retry patches pass through the normal guard, including reasoning-budget
  verifier and semantic derivations.
- Existing result schema keys remain unchanged; metadata is additive.

## 5. Metadata additions

Add to `test_audit` metadata (all additive):

```json
{
  "revision_completeness_enabled": true,
  "completeness_called": true,
  "completeness_parse_ok": true,
  "completeness_elapsed_s": 12.4,
  "completeness_recovered": ["F1"],
  "finding_coverage": [
    {
      "id": "F1",
      "lens": "spec_true_breaks_tests",
      "test_names": ["test_..."],
      "patched_tests": ["test_..."],
      "addressed_by_revision": true,
      "addressed_by_guard": true
    }
  ],
  "revision_unaddressed_findings": [],
  "revision_unverified_findings": []
}
```

Also add corresponding fields to:

- `buildchain/bench_full_suite_parallel.py` per-case metrics and seed summary:
  - `completeness_called`
  - `completeness_recovered`
  - `revision_unaddressed_findings` count
  - `revision_unverified_findings` count
- `buildchain/design_heldout_bench.py` summary aggregation if useful for
  `summarize_report`.

## 6. Tests

Add focused tests in `tools/test_test_audit.py`:

1. **Completeness retry recovers omitted finding**
   - First revision returns a patch for one test only.
   - Accepted findings include another `spec_true_breaks_tests` finding naming
     a second test.
   - Retry returns a patch for the second test.
   - Assert:
     - `completeness_called is True`
     - `completeness_recovered == ["F1"]`
     - both patches applied through guard
     - `tests_changed` includes both tests.

2. **Completeness retry still omits finding**
   - Retry returns empty patches.
   - Assert `revision_unaddressed_findings` contains the finding id, original
     test unchanged.

3. **Guard rejects recovered patch**
   - Retry returns patch; guard rejects it.
   - Assert `revision_unverified_findings` contains finding id,
     `patches_applied == []`.

4. **Multi-test finding rules**
   - `spec_true_breaks_tests` naming 2 tests: patch for only 1 still triggers
     retry.
   - `spec_violating_passes_tests` naming 3 tests: patch for 1 does not trigger
     retry.

5. **Disabled flag compatibility**
   - `DESIGN_HELDOUT_TEST_AUDIT_REVISION_COMPLETENESS=0` skips retry call and
     preserves prior call counts.

6. **Metadata/summary integration**
   - Verify run_case report contains additive coverage fields and
     `bench_full_suite_parallel._metrics` reflects them.

## 7. Validation sequence

1. Run focused tests:

```powershell
python -m pytest tools\test_test_audit.py tools\test_invariant_deterministic_semantics.py -q
```

2. Run invariant CPU suite:

```powershell
python tools\run_tasks.py invariants
```

3. Run design-bench CPU suite:

```powershell
python -m pytest tools\test_design_heldout_bench.py -q
```

4. Live single-case replay/run on H1:
   - verify semantic `F1` is now patched by completeness retry;
   - verify guard derives and approves/rejects the retry patch;
   - verify `baseline_failure_origin` is no longer generation failure for that
     test.

5. Full H1-H24 7-stream guarded run:
   - compare against `full-suite-guard-refined-20261229` and
     `full-suite-guard-refined2-20261229`;
   - report `revision_unaddressed_findings` count,
     `completeness_recovered` count, baseline-clean/pass/strict, wall time,
     guard/log stats.

Estimated cost: one extra revision call only for cases where findings are
omitted; in H1-like cases it should directly fix the semantic failure without
changing guard design.
