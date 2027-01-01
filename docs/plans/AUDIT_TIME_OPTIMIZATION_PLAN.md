> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel runs. This page is an implementation plan/evidence note, not the canonical onboarding or operating rules.

# Audit Time Optimization Plan

## Context and Evidence

The completed generic sweep `full-suite-generality46-20261231` showed that
most wall time is spent in the audit stack rather than deterministic
validation or generation:

| Stage | Summed per-case time | Key observation |
|---|---:|---|
| Generation | 9,132.7s | Includes static recovery |
| Audit/finding pass | 2,139.8s | Called in 24/24 cases |
| Semantic audit | **18,734.6s** | 48 passes for 24 cases (always 2) |
| Revision | 620.5s | |
| Guard review | **5,782.0s** | 15 cases; 12 patches approved, 41 rejected |
| Completeness | 59.2s | Recovered 6 items |
| Total per-case elapsed | 49,395.4s | Concurrent; sweep wall ~2,763s |

`selective_reasons` triggered in **24/24** cases. Standalone broad signals
such as `parametrized_cases` (22/24) and `multi_test_suite` (15/24) make
selective audit effectively always-on. Semantic pass 2 always runs even when
pass 1 is clean. Guard review runs with full reasoning budget on every
candidate that survives deterministic prechecks, including trivial patches.

For comparison, the deterministic additions (local-class attribute guard,
pure local-helper evaluation, pure-assertion checks) cost only milliseconds
per test in replay, and the logic verifier is default-off. They are not the
source of sweep latency.

## Goals

- Reduce audit-stack time materially without weakening deterministic gates.
- Keep all audit selection/pass/guard decisions public-only and test-blind.
- Keep task-specific tuning and held-out fixture changes out of `harness/`.
- Preserve pass/strict quality on representative sweeps and keep all CPU
  gates green.
- Measure every optimization with per-stage metadata and saved-run evidence.

## Non-Goals

- Do not remove deterministic validation or model guard safety entirely.
- Do not use implementation/gold/mutant/evaluation outcomes to select audit
  cases or skip criteria.
- Do not alter held-out fixtures, task prompts, or benchmark scoring rules.
- Do not change the default logic verifier mode from `off` as part of this
  workstream.

## Optimization 1: Adaptive Semantic Audit Passes

### Current behavior

`test_audit.py` resolves `semantic_passes()` from
`DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC_PASSES` (default 2) and unconditionally
runs all configured passes for every audited test suite. In sweep46 this was
48 semantic model calls over 24 cases and 18,735 summed seconds, while 5
semantic findings survived overall.

### Planned change

1. Add a pass-2 decision policy in public test-audit orchestration:
   - Pass 1 always runs when semantic audit is enabled.
   - Pass 2 runs only when pass 1 leaves one or more triggers:
     - any parse failure / unparseable semantic reply,
     - a `contradiction` assertion or kept semantic finding,
     - unverified assertions (`checked < expected`) or non-trivial coverage
       gaps,
     - high-risk test selection signals already computed before pass 1,
     - optional configurable threshold/high-risk policy.
2. Add explicit environment control:
   - Keep `DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC_PASSES=1|2|...` for fixed
     behavior.
   - Add `DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC_PASS2=adaptive|always|never`
     (default `always` until A/B validation accepts a switch to `adaptive`).
3. Record per-pass metadata in `test_audit`:
   - `semantic_passes_configured`, `semantic_passes_run`,
   - per-pass parse status, findings count, assertion coverage,
   - `semantic_pass2_decision` and `semantic_pass2_skip_reason`.
4. Ensure findings/traces from pass 1 are retained exactly as before when
   pass 2 is skipped; do not weaken duplicate suppression or completion
   checks.

### Validation

- Unit tests with scripted `chat_fn`:
  - clean pass 1 -> pass 2 skipped with reason;
  - contradiction / coverage gap / parse error -> pass 2 runs;
  - explicit `always`/`never`/fixed count behavior preserved.
- Replay saved audits or run a small model A/B comparing pass count and
  pass/strict outcomes; target ~40-50% semantic call reduction with no
  pass regression on representative cases.

## Optimization 2: Tighter Selective Audit Triggers

### Current behavior

`selective_reasons` appends many broad signals independently. In sweep46:
- `parametrized_cases`: 22/24
- `multi_test_suite`: 15/24
- multiple other triggers per case
- audit called: 24/24

### Planned change

1. Replace standalone OR-any trigger behavior with a scored/tiered policy:
   - **Always-trigger (high precision):**
     - deterministic `literal_with_public_formula` conflict signal,
     - static-recovery-used signal only when combined with another risk
       signal or when recovered tests contain new expectations,
     - explicit parse/coverage/risky-public-state signals that already
       require review,
     - `multi_invariant` only when multiple invariants share a test file or
       conflict, not simply because count >= 2 if avoidable.
   - **Structural signals requiring corroboration:**
     - `parametrized_cases`, `multi_test_suite`, `ordering_semantics`,
       `state_isolation_semantics`, `validation_heavy`,
       `literal_heavy_suite` contribute to a bounded score; require either
       one high-precision trigger or a small number/combination of structural
       signals.
2. Preserve `DESIGN_HELDOUT_TEST_AUDIT=always` to force full audit for
   diagnostics and comparison runs; `off` remains off.
3. Record selection score/components in audit metadata for calibration; do
   not hide trigger reasons.

### Validation

- Unit tests for representative synthetic suites proving:
  - high-precision signals still audit;
  - a plain suite with only the old broad signal no longer automatically
    audits;
  - `always`/`off` behavior unchanged.
- Compare audit coverage and pass/strict on one full sweep and saved-case
  offline selection analysis. Target a material audit call reduction from
  24/24 while retaining pass rate and no audit-introduced baseline failures.

## Optimization 3: Lighter Guard Routing for Trivial Patches

### Current behavior

Guard review runs for every candidate that survives deterministic
prechecks. In sweep46 it spent 5,782 summed seconds for 15 cases, with 41
rejections and 12 approvals. Some candidates have only trivial/no-semantic
changes that deterministic checks already validate.

### Planned change

1. Reuse existing `_semantic_changes` / `_weakening_deltas` classification to
   route candidates:
   - **Full guard review:** any patch that changes assertions, expected
     values, parametrized rows, raises/rejection checks, imports/helpers
     affecting behavior, or removes/weakens checks.
   - **Lightweight path:** comment/whitespace-only or formatting-only
     changes with no semantic/allowed-removal delta, after deterministic AST,
     public validation, and weakening checks pass.
   - **Reject before guard:** any patch that changes tests outside the
     authorized finding set or fails deterministic structural/semantic
     invariants (already mostly covered by prechecks).
2. Keep full guard mandatory for any candidate requiring derivations,
   authorized removals, or any uncertainty; never bypass full guard for
   behavior changes.
3. Add metadata: `guard_review_path` (`full` / `trivial_accept` /
   `deterministic_reject`), so cost/benefit is measurable.

### Validation

- Unit tests for all routing outcomes and regression tests ensuring
  weakening/removal/derivation patches still go through full guard.
- Run model A/B if needed; expected savings are smaller than semantic/audit
  selection but reduce guard rejections and latency on trivial patches.

## Optimization 4 (Optional): Static Recovery Cost Caps

Static recovery was mostly useful in sweep46 (13 extra attempts across 8
cases; 7 recovered; 2 fresh attempts: one recovered, one exhausted), so no
immediate change is recommended. After the larger wins above, evaluate:

- fresh fallback only when diagnostics changed after patch recovery and the
  best score did not improve,
- cap total recovery rounds per case across invariants,
- record per-attempt predicted tokens/time for cost attribution.

## Logic Verifier Experimental Run

To gather calibration/overhead data without changing production defaults or
blocking behavior:

- Run a separate full sweep with the constrained logic verifier in **`warn`**
  mode only.
- Use the prompted zero-shot provider via an injected chat adapter backed by
  the same per-case model chat and GPU limiter.
- Keep default-off behavior unchanged in `harness/`; the experimental driver
  wraps `pv_mod.validate_public_tests` only for this run and records sidecar
  summary metrics.
- Conservative budgets for this first run:
  - mode: `warn`
  - `MAX_SEGMENTS=2` per test,
  - no retries,
  - bounded context/segment chars,
  - bounded total tokens per test,
  - timeout large enough to allow queue wait on the shared model server,
  - shared cache across repeated validation calls within a case.
- Capture:
  - verifier invocation count, segment/status counts, warning/escalation
    counts, label distribution, latency/tokens if reported,
  - public-validation warnings emitted,
  - no blocking from verifier in this run.
- Output directory: a separate `full-suite-...-logicverifier-warn-...` run.
- Queue only after the current post-helper sweep completes (GPU exclusive),
  or as a dependent gpuq job.

## Rollout Sequence

1. Let the current full sweep finish and inspect its results; do not modify
   harness during a running sweep.
2. Implement adaptive semantic pass policy and tighter selective triggers
   behind explicit env controls/default-safe settings; add CPU tests.
3. Run targeted CPU gates, purity/generality/hygiene, quality ratchet.
4. Run a comparison full sweep; inspect pass/strict, audit calls, semantic
   passes/findings, guard time, and audit-introduced baseline failures.
5. If pass/strict holds, enable adaptive pass 2 / tighter select defaults in
   benchmark configs; otherwise tune thresholds with saved evidence.
6. Implement logic-verifier production integration hook separately (adapter
   fix for `(messages, n)` chat callables, optional per-case chat provider),
   keep default off, and review the experimental warn run metrics before any
   `escalate` or `block` rollout.
7. Optionally implement lighter guard routing after A/B measurement.

## Acceptance Criteria

- Adaptive semantic pass 2 can skip clean pass-1 cases with explicit metadata
  and test coverage; fixed pass counts still work.
- Selective audit no longer treats broad standalone signals such as
  parameterized tests as sufficient by themselves; `always`/`off` remain
  available.
- No new held-out identifiers, fixture phrases, or task-specific heuristics
  enter `harness/`.
- Full CPU suite and false-positive audit remain green (69/0); quality ratchet
  and line caps remain green.
- Comparison sweep shows measurable audit/semantic time/call reduction with no
  pass-rate regression and no audit-introduced baseline failures.
- Logic verifier warn sweep records sidecar metrics with zero blocking and no
  default behavior change.

## Implementation Status (2026-12-31)

Implemented generically while the verifier-enabled sweep was running:

- `harness/design/audit_speedups.py` (new, 559 lines): adaptive pass-2 policy,
  tiered selective-trigger analysis, and trivial-patch guard routing.
- `harness/design/test_audit.py`: reduced from 2946 to 2928 lines (under the
  frozen baseline cap); wired the new policies with metadata and env toggles.
  - `DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC_PASS2=adaptive|always|never`
    (default `adaptive`), preserving fixed pass counts and explicit `1`.
  - `DESIGN_HELDOUT_TEST_AUDIT_SELECTIVE_POLICY=legacy|tiered` (default
    `tiered`), preserving `DESIGN_HELDOUT_TEST_AUDIT=always/off`.
  - Lightweight guard routing for AST-identical trivial patches; all
    semantic/assertion/removal/derivation changes remain full-guard.
- `tools/test_invariant_audit_speedups.py` (new, 11 neutral synthetic tests,
  registered in `run_cpu_checks.py`).
- Targeted verification: 124 passed across new/audit/invariant/purity/
  generality/hygiene tests; independent rerun of speedup+purity+hygiene: 19
  passed; quality ratchet green with zero violations. Full CPU suite remains to
  be rerun after the active GPU sweep completes.
