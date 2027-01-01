> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel runs. This page is an implementation plan/evidence note, not the canonical onboarding or operating rules.

# Blind-Path-Only Two-Stage Correctness/Audit Plan

Date: 2026-12-30
Scope: `harness/design/test_audit.py`,
`harness/invariant/support/public_validator.py`,
`harness/invariant/support/test_preprocess.py`,
`harness/invariant/support/static_recovery.py`,
`buildchain/design_heldout_bench.py`, related tests.
Status: planned; optional/additive mode so default behavior stays compatible.

## 1. Objective

In the **blind held-out path**, separate test-suite work into:

1. **Correctness gate + repair:** fix structurally/semantically invalid
   generated tests using only public information, and mark which tests are
   correctness-clean.
2. **Coverage audit:** run the adversarial/coverage audit only on
   correctness-clean tests so coverage-driven patches cannot be applied to
   tests that are already broken, and cannot obscure remaining correctness
   failures.

Important constraint: **a blind run cannot know the true hidden baseline
result before freezing.** Baseline execution against the hidden implementation
is held-out evaluation and must never feed prompts, recovery, audit, or gate
decisions. In blind mode, the "passing baseline" gate is therefore a
**public correctness gate** (syntax/collection/conformance/deterministic
semantics/public rules), not an execution result. Actual baseline execution
may be used by the same interface only in explicit non-blind/test-aware modes.

## 2. Non-negotiables

- Blind generation, static recovery, correctness repair, audit, and evaluation
  receive only spec, public contract, public invariants, and generated tests;
  never hidden source, gold tests, hidden mutants, baseline tails, visible
  probes, or evaluation results.
- No implementation execution in the blind path before freeze.
- Core `harness/` stays generic: no task IDs, fixture vocabulary, or
  benchmark-specific phrases.
- Preserve CLI/env/result schemas; new per-test gate/audit metadata fields are
  additive.
- Fail closed/skip on ambiguous public diagnostics rather than inventing
  correctness errors.
- Bounded model calls/time; retry/rejection feedback stays opt-in via existing
  env flags.
- Existing default behavior remains available for A/B comparison; the
  two-stage blind gate is an explicit opt-in initially.
- Every stage change has neutral synthetic regression tests.

## 3. Why This Split

Current audit mixes two lenses in one revision pass:

- `spec_true_breaks_tests` = **correctness** issue (test contradicts public
  spec);
- `spec_violating_passes_tests` = **coverage/strictness** issue (missing
  required case/assertion).

Observed in sweeps:
- Coverage audit changes on already-passing suites frequently increase
  strictness/mutation coverage.
- When the post-audit suite still fails baseline, changed failing tests were
  not reliably repaired (H6/H16/H22 stayed failing); audit also occasionally
  introduced new baseline failures (H7/H16/H12 in earlier rounds).
- Therefore correctness repair and coverage augmentation should be isolated:
  a coverage patch must not be accepted for a test that fails the public
  correctness gate; a correctness failure must not be buried under coverage
  edits.

## 4. Target Architecture

### 4.1 Public correctness gate (per test function)

New helper module, e.g.
`harness/invariant/support/correctness_gate.py` (or a clear split inside
`public_validator.py`):

```python
check_test_correctness(tests, *, invariant, contract, invariants,
                       features) -> {
  "tests": [                             # normalized/split per-function entries
    {"name": str, "ok": bool,
     "correctness_blocking": [diag, ...],
     "coverage_blocking": [diag, ...],
     "coverage_warnings": [diag, ...],
     "repairable": bool}
  ],
  "correctness_blocking": [...],
  "coverage_blocking": [...],
}
```

Split public diagnostics into two classes:

- **Correctness (gate):** syntax/AST/collection validity (`ast_problems`,
  `pytest_static`, imports/params/fixture shape), contract conformance
  (unknown APIs, wrong signatures/exceptions/protocols), deterministic
  semantics (descriptor/type/bound/shape/tautology/default-equivalence),
  contract formula/example rules, runtime/test-quality blocking errors,
  malformed metadata/structure required to execute the test.
- **Coverage/strictness (post-gate):** missing case obligations, coverage
  warnings, missing negative/boundary/branch coverage, semantic
  valid-but-incomplete assertions, sizing/consolidation guidance. These do
  **not** block correctness eligibility.

Per-test isolation:

- Normalize/split multi-function entries and `Test*` methods via
  `test_preprocess.split_multifunction_tests` before gating.
- Evaluate each test function independently so one malformed test does not
  mark sibling tests in the same code blob ineligible.
- Keep a stable key (`entry_name` / function name) to map gate results back to
  the full test list.

### 4.2 Stage A — correctness repair (public-only)

For each test with `ok=False` correctness blocking diagnostics:

- Run a bounded `repair_correctness_tests(...)` loop (reuse static-recovery
  helpers/prompts; correctness diagnostics only, no coverage findings).
- Repair only the named failing test function; preserve sibling functions,
  helpers, imports, and unrelated assertions (dropped-test protections apply).
- After every candidate repair, deterministically rerun the correctness gate;
  accept only when the target test becomes `ok=True` and no other test becomes
  incorrect.
- Stop after bounded rounds; on failure leave the original/failed test
  unchanged and mark `correctness_blocked`/`correctness_repair_failed`.
- Do not send coverage findings or `spec_violating_passes_tests` findings to
  this stage.

Non-blind extension point (not used blind): a caller may supply
`baseline_checker` evaluated on the visible workspace; Stage A then also sends
baseline-failing tests through the same repair loop. Blind callers never pass
this callback.

### 4.3 Stage B — coverage audit only on eligible tests

- Compute `eligible_names = {test.key for test in gate if test.ok}`.
- Call `run_test_audit(..., eligible_names=eligible_names, ...)` (new optional
  argument; default `None` preserves current behavior):
  - Model receives only eligible test entries for audit/revision, or receives
    all with ineligible entries explicitly excluded from patch targets.
    Simpler/safer: audit payload contains eligible tests only; ineligible tests
    stay outside audit and are merged back unchanged afterwards.
  - If no eligible tests: skip audit, record
    `audit_skipped_reason="no_correctness_clean_tests"`.
- Restrict Stage B accepted findings to coverage lens
  (`spec_violating_passes_tests`) by default in two-stage mode. If an auditor
  returns `spec_true_breaks_tests`, route it to the correctness repair queue
  (Stage A) rather than applying it as a coverage patch; after repair it may
  be re-gated and optionally re-audited.
- Patch pipeline:
  - candidate patch targets only eligible names;
  - existing guard/precheck/dropped-test/removal protections remain;
  - **post-patch correctness gate:** before applying an approved patch,
    re-run the deterministic correctness gate on the patched test; reject if
    it introduces correctness blocking diagnostics;
  - existing guard/derivation/expected-value checks remain.
- Re-merge audited eligible tests with untouched correctness-blocked tests
  using stable keys; preserve original list order where possible.

### 4.4 Orchestration in blind benchmark path

In `buildchain/design_heldout_bench.py` blind/non-self-test path:

1. generation/static recovery (existing);
2. `public_validator` normalized diagnostics;
3. if opt-in two-stage mode enabled:
   - Stage A correctness gate + bounded public repair;
   - Stage B coverage audit on `eligible_names`;
4. freeze and evaluate against implementation as before (no feedback).

Longer term, Stage B can be invoked for top-K eligible tests/testsets when
audit budget is limited; eligibility map still applies.

### 4.5 Metadata/reporting (additive)

Report/audit metadata additions:

```json
"blind_correctness_gate": {
  "enabled": true,
  "eligible_tests": ["test_a", "test_b"],
  "blocked_tests": ["test_bad"],
  "blocking_counts": {"syntax_error": 0, "contract_formula_mismatch": 1},
  "repair": {
    "called": true, "rounds": 1, "recovered": ["test_bad"],
    "failed": [], "skipped": []
  }
},
"test_audit": {
  "stage": "coverage_audit_after_correctness_gate",
  "eligible_only": true,
  "skipped_ineligible_tests": ["test_bad"],
  "correctness_findings_routed": 0,
  "post_patch_gate_rejected": 0
}
```

All fields additive; default single-stage runs unchanged except optionally
recording empty gate metadata.

## 5. Feature Flags / Compatibility

- Add opt-in env/config flag, e.g.
  `DESIGN_HELDOUT_TEST_AUDIT_BLIND_GATE=1` (default `0`) or a benchmark feature
  token `blind_gate`; keep existing `DESIGN_HELDOUT_TEST_AUDIT`,
  `..._REJECTION_RETRY`, `..._PRECHECK_RETRY` semantics unchanged.
- `run_test_audit(..., eligible_names=None, allowed_lenses=None,
  post_patch_validator=None)` defaults preserve exact current behavior and call
  counts.
- Non-blind/self-test path can optionally pass a `baseline_checker` callback
  through the same eligibility interface; no baseline info enters blind calls.
- Existing result schemas unchanged; new metadata additive.

## 6. Regression/Test Plan

Add neutral synthetic tests (in `tools/test_harness_generality.py` or new
`tools/test_blind_correctness_gate.py`):

1. Mixed suite: one syntax/conformance-invalid test + one clean test →
   invalid test blocked from coverage audit; clean test eligible; invalid test
   remains present in final list.
2. Correctness repair recovers a fixable test (e.g. invalid parametrize row)
   using only public diagnostics; re-check passes; sibling tests unchanged.
3. Unrepairable test remains visible as `correctness_blocked`, audit skipped if
   no eligible tests (`no_correctness_clean_tests`).
4. Coverage audit cannot target or mutate a correctness-blocked test.
5. A coverage patch that introduces a correctness error is rejected by
   post-patch gate.
6. Coverage finding applied to eligible test does not affect sibling invalid
   tests.
7. `spec_true_breaks_tests` returned during coverage stage is routed to
   correctness repair, not applied as coverage patch.
8. Model-rejection retry and precheck retry remain bounded and opt-in; default
   call counts unchanged.
9. Per-test isolation: multi-function code blob with one invalid function and
   one valid function splits/gates independently.
10. No hidden data in prompts/metadata: only public diagnostics/contract text;
    purity scan passes with no fixture vocabulary.
11. Existing 238 invariant tests, 69/0 false-positive probes, purity/generality
    tests, design-bench tests, onboarding docs stay green.

## 7. Sequencing

1. **WP-B1 Diagnostic split:** classify `public_validator` diagnostics into
   correctness vs coverage; expose per-test gate helper without changing audit
   behavior; regression tests.
2. **WP-B2 Per-test normalization + correctness repair:** split functions/class
   methods, run bounded Stage A repair on correctness blockers only; keep
   visibility of unresolved failures; metadata.
3. **WP-B3 Eligibility-aware audit API + post-patch gate:** optional
   `eligible_names`, `allowed_lenses` routing, `post_patch_validator`,
   merge-back; tests for isolation/no-mutation of ineligible tests.
4. **WP-B4 Blind benchmark integration behind flag:** enable opt-in in
   `design_heldout_bench.py`; keep non-blind baseline hook separate.
5. **WP-B5 Sweep validation:** run fresh H1-H24 with two-stage blind gate and
   compare pass/strict, baseline failure origins, audit-introduced failures,
   recovery/retry totals, and wall time against baseline
   (20/24 pass, 11/24 strict) and current cleaned-code sweep results.
   Acceptance target: no audit-introduced baseline failures; correctness-
   blocked tests never touched by coverage audit; pass floor ≥20/24; strict
   moving toward ≥18/24; no leakage; CPU suites green.

## 8. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Public correctness gate misses a true public error or falsely blocks a valid test | Conservative classify: blocking only deterministic high-confidence rules; warnings/ambiguous diagnostics stay coverage-side or non-blocking; gate replayable and synthetic-tested. |
| Blind path cannot know hidden baseline pass/fail | Document limitation; gate is a public correctness proxy only; never execute hidden implementation before freeze; non-blind baseline checker is a separate injected extension. |
| Extra Stage A calls increase latency | Bounded rounds; only failing tests; opt-in flag; skip Stage A if no correctness blockers; reuse deterministic repair before model calls. |
| Audit loses useful findings because tests are ineligible | Correctness findings route back to Stage A; repaired tests become eligible in later bounded pass; stuck tests remain visible in reports. |
| Sibling tests lost during repair/merge | Split per-test, preserve untouched entries by stable key, keep dropped-test protections, re-run gate on full result. |
| Schema/model compatibility | Additive metadata only; optional audit args default None preserve current behavior/call counts; existing env flags retain semantics. |
| Task-specific overfit re-enters via gate rules | Purity/generality tests scan all harness and use neutral synthetic mixed suites. |
