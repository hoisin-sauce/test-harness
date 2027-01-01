> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel runs. This page is an implementation plan/evidence note, not the canonical onboarding or operating rules.

# High-Value Generic Harness Fixes Plan

## Context

Recent failure and non-strict investigations revealed recurring harness issues
independent of any one held-out case:

1. **Guard/precheck rejects valid repairs**
   - Deterministic precheck rejects additive parametrized rows/assertions
     because it only recognizes an explicit contract `rules.formula` field,
     ignoring executable test-local reference helpers and explicit exception/
     negative rows backed by public text.
   - Additive assertions/rows are sometimes classified as removal/weakening.
   - Adding a new test function can violate exact-named-test checks.
   - Guard derivations use brittle token/arithmetic heuristics in some cases.
   - Rejected patches often produce no actionable feedback or bounded retry.

2. **Revision patches are all-or-nothing and bookkeeping is wrong**
   - One wrong added row/assertion causes rejection of an otherwise-correct
     fix in the same test.
   - Dropped/no-op patches can be accepted via `trivial_accept` and falsely
     marked `addressed_by_revision`/`addressed_by_guard`.
   - `trivial_accept` must not resolve semantic findings without a real
     semantic change.

3. **Obligation IDs and recovery behavior are inconsistent**
   - Initial prompts can show statement clause IDs while validators block on
     contract/case/branch IDs not shown.
   - Contract-derived branch IDs can lack aliases mapping to statement branch
     IDs.
   - Best-attempt selection by blocker count can revert to an earlier worse
     suite after later recovery fixes metadata/coverage.
   - Recovery history accumulates full prior turns and truncates target test
     code.
   - Contradiction diagnostics omit assertion lines/expressions and clear
     reconciliation instructions.
   - Fresh fallback syntax failures cascade into duplicate parse errors and
     spurious coverage blockers.

4. **Generation/audit do not systematically isolate boundaries/partitions**
   - Missing one-factor negative cases where only the target validation branch
     fails (other branches masked it).
   - Missing disjunct isolation for stateful/duplicate/full/rejected branches.
   - Boundary tests use only exact multiples or one neighbor; no fractional/
     off-grid values, exact quantifier counts, character/separator classes,
     status/range partition classes, or post-truncation delimiter cases.
   - Hint obligations are often reported uncovered yet suite remains `ok=true`;
     broad clause `covers` can mask shallow behavioral coverage.

5. **Audit grounding/selection gaps**
   - Some simple value/parse suites skip model audit entirely and leave
     mutation-partition gaps.
   - Audit can emit speculative false positives (e.g. treating an empty-state
     condition as a constant-return rule) and duplicate findings.
   - Audit misses mutation-oriented partitions such as status ranges,
     quantifier multiplicity, separator classes, and disjunct masking.

All fixes must stay generic/public-only: no held-out IDs, fixture phrases,
package/symbol names, or domain-shaped keyword heuristics in `harness/`; no
fixture changes.

## Workstream 1: Guard/Precheck Acceptance and Revision Reliability

### 1A. Accept valid additive repairs generically

- Extend deterministic precheck/guard support in `test_audit.py` and helper
  modules (`audit_guard_helpers.py` / new `revision_guard_checks.py`):
  - Allow additive literal parametrized rows/assertions when:
    1. an executable test-local pure reference helper exists and evaluating
       it on the new row's literal inputs matches the new expected value
       (exactly, via existing bounded pure evaluator); OR
    2. the row/assertion is an explicit documented exception/rejection case
       whose expectation matches a quoted public raises/validation clause
       (negative rows do not require a formula); OR
    3. the added relation/assertion follows directly from a quoted public
       rule and guard derivation checks verify it.
  - Do not require contract `rules.formula` when a test-local reference oracle
    or explicit public clause is sufficient.
  - Never auto-derive/accept a test-local helper as authoritative if it
    conflicts with an explicit public rule or another assertion; retain
    conflict checks.
- Classify patch changes at AST semantic level:
  - Distinguish additive changes (new test function, new assertion, new
    parametrized row, new import/helper) from modifications/removals.
  - Do not treat pure append-only assertion/row additions as `removal patch`
    or weakening; preserve existing rows/assertions requirement.
  - Allow adding a standalone new test function when the finding explicitly
    requests new coverage; exact-named-test checks should apply to edits of
    existing tests only, with new function names validated by public policy.

### 1B. Per-change isolation and bounded retry

- When a revision patch includes multiple independent changes and one hunk is
  invalid:
  - Prefer deterministic extraction of a safe subpatch that preserves only
    valid corrections/additions (all original assertions/rows retained);
    do not apply if ambiguity exists.
  - Otherwise return a targeted guard-rejection reason and perform at most one
    bounded revision retry (`DESIGN_HELDOUT_TEST_AUDIT_REJECTION_RETRY` or
    dedicated precheck retry) asking for a minimal replacement that drops the
    offending added row/assertion while keeping the valid fix.
  - Never enable unbounded retries; preserve default call budget with explicit
    env/config.
- Revision prompt explicitly requires:
  - minimal diff fixing only cited finding(s);
  - preserve existing tests/assertions/rows verbatim except the specific
    broken line(s);
  - append new rows/new test rather than rewriting entire function when
    fixing coverage gaps;
  - no unrelated type/order/extra-validation additions.

### 1C. Fix trivial/no-op and bookkeeping

- `trivial_accept` may only apply to truly formatting/comment-only changes
  with no pending semantic finding requiring that test to change; it must not
  mark a finding addressed.
- Exact AST-identical/no-op candidate patches are rejected/ignored
  deterministically before guard; no `tests_changed`/finding coverage.
- `addressed_by_revision` is true only for applied candidates that actually
  modify the relevant test and survive validation.
- `addressed_by_guard` is true only when the applied patch passed full guard
  and covers the finding's missing behavior/rows; precheck rejection or
  guard rejection must leave it false/unverified.
- Add regression tests for H9/H17-style cases: guard-rejected finding remains
  unaddressed; no-op patch cannot address finding; valid fix + invalid extra
  hunk either applies safe subpatch or retries minimally.

### 1D. Improve guard derivation checking

- Replace brittle substring/token arithmetic checks where possible with
  structured expected-value comparison using existing pure evaluator/JSON
  values; avoid rejecting plausible derivations due formatting.
- Keep full guard mandatory for removals, expected-value changes, new
  validation/raises behavior, or uncertain derivations.
- Unit tests for correct/incorrect arithmetic/relation derivations across
  formatting variants.

## Workstream 2: Obligation ID Consistency and Recovery Behavior

### 2A. Single visible ID vocabulary

- Ensure prompt/card renderers and validators derive exact same case/branch
  obligation IDs from the same public source.
- Render all validator-blocking case/branch IDs in a compact required-ID
  manifest at the end of the prompt/card (preserve IDs when truncating
  optional hints).
- Build alias mapping so statement branch IDs (`inv:branch:n`) and
  contract-derived branch IDs map deterministically; missing metadata
  diagnostics should list existing candidate test names that already exercise
  the branch, suggesting `covers`/`intent` update rather than implying absent
  behavior.

### 2B. Recovery selection and context

- Track per-attempt blocker families and semantic progress, not only raw
  counts. Prefer an attempt that fixes existing blocker families even if a
  newly added malformed test introduces additional transient blockers; never
  revert silently to an older suite without recording why.
- Fresh fallback should receive current unresolved diagnostics from the
  latest/best-progress attempt, not stale initial blockers.
- Persist per-attempt code snapshots (bounded) for diagnostics; preserve full
  code for tests named in diagnostics rather than truncating JSON mid-object.
- Build recovery context from compact current suite + current diagnostics
  snapshot instead of appending full prior conversation turns. Avoid prompt
  token growth across rounds.
- Normalize retry signatures by rule + obligation family/test, stripping line
  numbers; stop early on repeated semantic blocker family only when no
  progress.

### 2C. Actionable contradiction and syntax diagnostics

- Contradiction diagnostics must show:
  - line/expression for each conflicting assertion,
  - evaluated concrete values,
  - row inputs,
  - explicit reconciliation rule (align/remove conflicting literal or fix
    helper based on public rule; do not add a third assertion).
- Syntax-invalid tests: emit one parse/syntax diagnostic and suppress
  downstream coverage/assertion/obligation checks for that code (prevents
  cascading coverage noise).
- Fresh fallback producing syntax-invalid code may be followed by at most one
  bounded syntax repair attempt or discarded cleanly; never cascade.

## Workstream 3: Generic Boundary/Partition Coverage

### 3A. Prompt/obligation guidance

Add generic generation/audit lens instructions (fold into existing prompt
strings/cards without extra model calls):

- **One-fault negative cases:** every negative example must violate exactly
  the targeted rule while all other preconditions are satisfied. Reject
  examples where another guard (length/type/range/membership/ordering) also
  fails.
- **Disjunct isolation:** for behavior with OR/AND branches (duplicate/full,
  missing/empty, reject/accept), test each branch with other disjuncts not
  masking it.
- **Boundary neighborhoods:** test below/exact/above boundary and non-grid/
  fractional values where type allows; include immediate neighbor and far/
  negative extremes when public rule describes ranges.
- **Quantifier/class partitions:** for repetition/allowed-char/token rules,
  test zero/one/two occurrences and each stated character/type/status class
  (including excluded classes).
- **Transformation boundaries:** test truncation/trim/normalization at
  delimiter boundaries and resulting post-normalization values.
- **State-neighbor operations:** repeat a rejected/denied/duplicate operation
  in the same state/window, and interleave operations to catch state reset.
- **Partition grids:** derive dimensions (valid/invalid, present/absent,
  empty/non-empty, boundary classes) and ensure at least one row per relevant
  cell, using parametrization rather than duplicate tests.

Fold into `case_obligations.py`, `branch_isolation.py`, `prompts.py`
(string-only/capped), `semantic_defect_guidance.py`, and semantic audit lens.

### 3B. Enforce structured hints without overblocking

- Tighten `test_sizing.py` / `case_coverage.py`:
  - Structured hints/branch obligations with concrete derivable
    conditions should be coverage obligations with explicit severity; do not
    silently report `covered_hints=0` with `ok=true` when concrete hint rows
    were ignored.
  - Broad self-declared clause tags alone should not satisfy specific
    branch/hint coverage when deterministic metadata/code evidence shows no
    corresponding row.
  - Keep ambiguous hints advisory/warnings; fail closed only on explicit
    derivable obligations.

### 3C. Audit grounding and lenses

- Add generic audit checks/lenses:
  - verify “missing test” findings against existing test code before filing;
    if test exists but lacks metadata, recommend metadata link;
  - dedupe near-identical findings within/across passes;
  - require proposed expected values to match quoted public rules and any
    executable test-local reference helper; reject contradictory additions;
  - check partition/disjunct/boundary/quantifier/class/state-neighbor gaps;
  - prevent empty-state/conditional clauses from being interpreted as
    constant return rules (bind findings to quoted precondition/state).
- Ensure simple value/parse suites are not skipped if generic structured
  partition/validation risk signals exist; add deterministic lightweight
  audit checks for mutation-oriented partition gaps rather than forcing full
  model audit for all.

## Workstream 4: Validation and Rollout

### Tests

Add neutral synthetic CPU tests (no held-out/domain terms):

- Guard/precheck accepts additive literal row backed by test-local pure
  reference helper; rejects wrong expected value; accepts explicit
  documented exception row; still full-guards behavior/removal changes.
- New standalone test function accepted when finding requests new coverage.
- Safe subpatch / minimal retry when one hunk invalid; valid fix retained.
- No-op/trivial patch cannot mark finding addressed; guard-rejected finding
  remains unaddressed.
- Obligation ID prompt/validator matching, alias mapping, candidate test hint
  in diagnostic.
- Recovery selection favors progress over raw count; fresh uses current
  diagnostics; prompts bounded; per-attempt code preserved; syntax errors
  suppress cascades.
- Contradiction diagnostic includes expression/line/value/reconciliation.
- Boundary/partition guidance appears generically in prompts/cards; hint
  coverage warnings/blocking behave as designed; audit lens/finding dedupe/
  grounding scripted tests.

### Rollout

1. Phase 1: Guard/revision/bookkeeping fixes + tests; keep strict guard for
   genuine behavior changes; run full CPU/false-positive gates.
2. Phase 2: Obligation IDs/recovery behavior; CPU tests; fresh sweep A/B.
3. Phase 3: Boundary/partition obligations/prompt/audit lenses; CPU tests;
   sweep A/B tracking pass/strict/mutation misses.
4. Every phase: full `tools/run_cpu_checks.py --with-invariants`, 69/0 public
   false-positive audit, quality ratchet/line caps, onboarding docs, no
   fixture changes, logic verifier default off.

### Acceptance Criteria

- Valid additive/reference-helper/explicit-negative-row repairs no longer
  rejected; guard still blocks unsafe/behavior-changing patches.
- Revision/bookkeeping never marks no-op or rejected patches addressed.
- Obligation IDs prompt/validator consistent; recovery no longer reverts
  progress or bloats context; diagnostics actionable.
- Negative/boundary/partition branches are systematically required/tested;
  uncovered concrete hints are not silently `ok`.
- Audit findings grounded/deduped and mutation-oriented gaps covered.
- Comparison sweep shows improved strict/mutation scores and fewer
  false/blocked repairs with no pass regression, no audit-introduced baseline
  failures, and no fixture/task-specific logic added.

## Implementation Status (2026-12-31)

Implemented generically via subagents and integrated:

- `revision_guard_checks.py` + `revision_guard_patch.py` and `test_audit.py`
  wiring: additive helper/exception/reference-helper row acceptance, safe
  subpatch extraction, bounded retry, no-op rejection, corrected finding
  coverage bookkeeping, structured derivation verification.
- `branch_isolation.py` / `invariant_contract.py` / `case_obligations.py` /
  `case_coverage.py` / `static_recovery.py`: shared case/statement branch IDs
  and aliases, complete required-ID manifests, candidate-test metadata hints,
  progress-based attempt selection, bounded context/snapshots, richer
  contradiction diagnostics, syntax cascade suppression.
- `prompts.py` / `semantic_defect_guidance.py` / `branch_audit.py` /
  `test_sizing.py` / `audit_grounding.py`: generic one-fault/disjunct/
  boundary/quantifier/class/transformation/state-neighbor/partition guidance,
  concrete hint coverage enforcement, grounding/dedupe/expected-value helpers.
  Conservative conditional-to-constant misread filtering is wired for
  `spec_true_breaks_tests`; broader grounding helpers remain available for
  future calibrated integration after testing showed aggressive full-grounding
  would drop valid findings.
- New neutral tests added/registered:
  `test_invariant_revision_guard.py`, `test_invariant_obligation_visibility.py`,
  `test_invariant_partition_audit_grounding.py`.
- Targeted suites passed; `verify_public_validation_false_flags.py` is 69/0;
  quality ratchet green with all line caps satisfied. Full CPU gate is running
  in background and pending final confirmation.
