> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel runs. This page is an implementation plan/evidence note, not the canonical onboarding or operating rules.

# Generic Generation Semantic-Defect Fix Plan

## Context

The verifier-enabled sweep (`full-suite-logicverifier-warn-20261231`) had four
generation-origin baseline failures. Investigation showed four recurring
generic generation/validation failure modes:

1. Hand-written secondary assertions overgeneralized a public boundary rule
   and contradicted the test's own reference helper (e.g. asserting all
   collection elements are empty when only trailing/unfilled elements should
   be empty).
2. Reference helpers or secondary assertions added unstated constraints
   (uniqueness/deduplication, dictionary key order, exact `type()` checks)
   that were not stated in the public contract.
3. Expected side-effect sequences were derived from configuration parameters
   instead of the scripted response/control-flow sequence.
4. Derived/symmetry assertions reordered arguments incorrectly, causing the
   test to pass invalid inputs and fail before testing the intended relation.

Additional repair-pipeline issues amplified the failures:

- Audit findings sometimes correctly identified a defect, but the fix was
  rejected because the pure evaluator did not model a variable mutated through
  an injected callback/closure.
- Audit patches sometimes bundled an unjustified extra assertion, causing the
  guard to reject the entire patch and leave the original defect.
- Failed baseline behavioral tests were excluded from mutation scoring, which
  made otherwise covered areas appear weak and hid missing mutants.

All fixes must remain generic and public-only: no held-out IDs, package/symbol
names, fixture phrases, or domain-shaped keyword rules in `harness/`.

## Goals

- Prevent generated tests from inventing constraints or secondary assertions
  that contradict the explicit public rule/reference helper.
- Make pure-assertion validation aware of callback/closure mutation so valid
  repairs are not falsely rejected.
- Improve audit/revision behavior so one unjustified assertion does not block
  correction of a separate proven defect.
- Improve derived-assertion reliability (side-effect counts, symmetry/argument
  mappings) through generic guidance and audit checks.
- Keep all gates green and avoid extra model calls where possible.

## Non-Goals

- No task-specific checks, fixture edits, or special-cased Python patterns for
  one held-out case.
- No mutation-result feedback inside the blind held-out freeze.
- No weakening of deterministic public validation or guard safety.
- No new semantic-audit pass; fold checks into existing prompts unless a
  bounded deterministic check is justified.

## Fix Area 1: Secondary-Assertion Overgeneralization and Reference-Helper Consistency

### Problem pattern

A test has a correct reference oracle for a result variable, then adds an
independent hand-written block (often inside an `if`/loop over edge rows) that
asserts a stronger/unstated property and contradicts the oracle.

### Changes

1. **Generation prompt guidance (generic, string-only where module is capped):**
   - When a test defines a pure reference helper for expected results, derive
     every assertion about that result from the same helper/public rule; do not
     add independent hand-written secondary assertions that can disagree.
   - Never strengthen a boundary clause into a broader property (for example,
     turning "remaining/unfilled entries are empty" into "all entries are
     empty").
   - If an extra property is included, it must be directly entailed by a quoted
     public rule and must not conflict with the reference helper.
2. **Generic result-consistency deterministic check (where bounded pure
   evaluation can decide exactly):**
   - New helper module (e.g. `harness/invariant/support/secondary_assertion_checks.py`)
     evaluating bounded simple loop/conditional secondary assertions over an
     opaque result whose expected concrete value is known from an earlier
     `assert result == expected` or pure local helper evaluation.
   - Example generic pattern: if a test establishes `result == concrete_value`
     and later checks every element `for item in result: assert item == C`
     (or `assert result[0] == C`) for the same row, compare against the known
     concrete value; flag contradiction only when both evaluations are exact
     and definite.
   - Fail closed on unknown/unsupported/ambiguous loops, mutations, slices, or
     non-concrete values. No hard-coded domain words.
   - Reuse existing `_pure_assertion_conflicts` result-value tracking where
     possible; keep new logic in a small module to respect line caps.
3. **Semantic-audit lens update:**
   - Require checking every assertion in the test body, including nested
     `if`/loops/helper assertions, against the public rule/helper.
   - Explicitly flag (a) contradictory secondary assertions, (b) inferred
     constraints not stated in public text, and (c) overgeneralized boundary
     statements.
   - Findings use existing `spec_true_breaks_tests` / finding schema and must
     cite the exact public clause.

## Fix Area 2: Unstated Constraint Avoidance

### Problem pattern

Generated tests assert uniqueness/deduplication, dictionary insertion/key
ordering, or exact concrete types when the public contract does not require
them.

### Changes

1. **Generation and audit prompt rules:**
   - Do not infer uniqueness/deduplication from wording such as "order" or
     "first-seen order" unless the contract explicitly says duplicates are
     removed/unique.
   - Do not assert dictionary key iteration order unless explicitly specified.
   - Do not add exact `type(x) is T` assertions where the contract permits any
     compatible value/iterable; assert documented behavior/equality instead.
   - Every expected constraint must be traceable to an explicit public clause.
2. **Audit/public-contract check:**
   - Add a generic audit lens that lists unstated extra constraints in each
     test and requires a verbatim public quote for each.
   - Guard prompt explicitly rejects added `type(...) is ...`, key-order, or
     uniqueness assertions without public justification (guard already requires
     public quote for added checks; reinforce in prompt with concrete generic
     examples, no fixture terms).
3. **Reference-helper audit:**
   - In semantic audit, require comparing a test-local reference helper's
     transformation to the public rule, especially operations that can change
     multiplicity/order (dedupe/sort/filter/normalize), and flag unstated
     transformations.
   - Optional deterministic check for obviously unstated helper operations is
     not attempted unless public text extraction is unambiguous; otherwise
     rely on the semantic audit lens and fail closed.

## Fix Area 3: Side-Effect/Callback and Derived-Argument Correctness

### Problem pattern A: side-effect counts from parameter limits

A test scripted `[status, success]` with `retries=2` expected two sleeps even
though only one retry occurs. Repair tried to replace a literal with a
computed formula based on `range(2)`, preserving the wrong assumption.

### Problem pattern B: callback-mutated state falsely rejected

A repair assertion `sleep_calls == [0.1]` was rejected as a false pure
assertion because the pure evaluator did not account for `sleep_calls` being
mutated by an injected callback/closure.

### Changes

1. **Pure/callback mutation escape analysis:**
   - In `pure_assertion_checks` (or a small helper module), detect variables
     that escape by reference into an opaque call: passed as arguments,
     captured by a lambda/closure passed to a call, or mutated through a
     callback/list reference.
   - Treat escaped mutable variables as tainted/unknown for pure evaluation;
     never assert a pure false result for `var == ...` when `var` could have
     been mutated by an opaque/callback call.
   - Also track direct `var.append`/index mutation as already implemented.
   - Add regression tests covering lambda callback mutation, closure mutation,
     method on fake object, and normal non-escaped lists.
2. **Generation guidance for side-effect/call-count expectations:**
   - Derive expected callback/sleep/call sequences from the scripted response
     sequence and documented control flow, not from `retries`/limit parameters.
   - For every scripted response sequence, compute expected successful result,
     failure exception, and side-effect calls explicitly.
3. **Derived/symmetry assertion guidance and audit checks:**
   - When a test checks symmetry/permutation/derived-input behavior, construct
     the transformed argument tuple explicitly from the public signature's
     parameter names/positions and verify it remains in the documented domain;
     never reorder arguments ad hoc in the call.
   - Semantic audit must simulate derived calls by binding arguments to
     parameter names and flag calls that produce invalid inputs even when the
     intended relation is plausible.
   - Prefer a small helper that computes the permutation from the original
     argument mapping so the same mapping is used consistently.

## Fix Area 4: Repair/Guard Pipeline Handling

### Problem pattern

- A correct audit fix was rejected by `false_pure_assertion` due callback
  mutation (addressed by Fix Area 3.1).
- An audit patch bundled an unjustified extra assertion with a valid fix, so
  the whole patch was rejected and the original defect remained.

### Changes

1. **Minimal-patch revision prompt:**
   - Require each patch to fix only assertions needed for the cited finding;
     never bundle unrelated type/order/extra-validation assertions.
   - If a finding requires replacing a secondary assertion, explicitly remove
     or correct the contradictory secondary block rather than adding another
     independent assertion.
2. **Guard rejection diagnostics and bounded repair:**
   - Preserve per-patch guard rejection reasons and expose them to existing
     revision/completeness retry logic when enabled.
   - Optionally extend bounded rejection retry to distinguish "valid finding
     fix plus extraneous added check": ask for a minimal replacement patch that
     drops only the unjustified extra check.
   - Keep retries bounded and behind existing env/feature controls; do not add
     extra model calls by default.
3. **No mutation score changes during freeze:**
   - Keep scoring as-is; improving baseline test validity and coverage is the
     fix, not changing mutation score thresholds.

## Module and Integration Plan

### New/changed modules

- **New** `harness/invariant/support/secondary_assertion_checks.py` (<=1000
  lines, no broad excepts): bounded loop/conditional secondary assertion
  consistency checks over concrete expected results.
- **Update** `harness/invariant/support/pure_assertion_checks.py`: callback/
  closure escape taint analysis and integration with secondary checks;
  preserve existing line/quality caps.
- **Update** `harness/invariant/support/public_contract_checks.py`: invoke new
  secondary assertion checker for each test where applicable.
- **Update** `harness/invariant/support/public_validator.py`: expose result
  metadata for new checks (no behavior change to default warnings/blocking
  beyond definite contradictions).
- **Update** `harness/invariant/prompts.py`: string-only prompt content edits
  preserving <=1027 lines; if no room, add generic guidance via
  `invariant_contract.py` / `case_obligations.py` cards (non-frozen).
- **Update** `harness/design/test_audit.py`: semantic/audit/guard prompt text
  and optional metadata; preserve <=2946 lines, extract to helper modules if
  needed.
- **Update** `harness/invariant/support/static_recovery.py` only if needed to
  include line/row context in diagnostics; preserve generic behavior.
- **New tests**:
  - `tools/test_invariant_secondary_assertions.py`
  - `tools/test_invariant_callback_taint.py`
  - extend neutral audit/prompt tests in existing/new test files.

## Implementation Phases

### Phase 1: Deterministic safety fixes

1. Implement callback/closure escape taint analysis in pure assertion checks;
   add regression tests including a synthetic callback-mutated list that
   should not be rejected.
2. Implement bounded secondary-assertion consistency checker and wire into
   public conflict checks; add positive/negative synthetic tests:
   - helper expectation plus contradictory all-elements loop rejected;
   - matching loop accepted;
   - unknown/unsupported loop skipped;
   - mutated/aliased result skipped safely.
3. Verify public false-positive audit remains 69/0 and CPU gates pass.

### Phase 2: Prompt and audit-lens alignment

1. Add generic guidance for:
   - reference-helper consistency and no independent contradictory secondary
     assertions;
   - no inferred uniqueness/order/type constraints without explicit public
     clauses;
   - side-effect expectations from scripted sequences, not limit parameters;
   - explicit argument mapping for symmetry/derived calls;
   - minimal patches fixing only cited defects.
2. Add semantic-audit lens for:
   - contradictory/overgeneralized secondary assertions;
   - unstated constraints in assertions/helpers;
   - derived call argument binding/domain validation.
3. Edit capped prompt modules only with net-zero line growth or extract helper
   text to new modules.
4. Add prompt-presence/generic-hygiene tests.

### Phase 3: Audit revision/guard recovery behavior

1. Ensure guard rejection reasons reach existing bounded retry paths; add
   minimal-replacement guidance for bundled patches.
2. Add scripted tests for:
   - valid fix + extra unjustified assertion -> repair request drops extra
     assertion;
   - callback-mutated state assertion accepted by pure checks;
   - no extra model calls by default.

### Phase 4: Validation and rollout

1. Run targeted neutral CPU suites plus full
   `tools/run_cpu_checks.py --with-invariants`.
2. Run `buildchain/verify_public_validation_false_flags.py` (must be 69/0).
3. Run quality ratchet, line-cap checks, onboarding docs, prompt purity/
   generality/hygiene tests.
4. Run a full held-out comparison sweep; inspect:
   - pass/strict counts,
   - baseline failure origins,
   - mutation scores/missed mutants,
   - audit/guard rejection rates and time.
5. Keep only changes with measurable pass/mutation improvement and no
   false-positive regressions; tune prompts/checks generically if needed.

## Acceptance Criteria

- Definite secondary assertion contradictions are blocked pre-freeze by generic
  bounded checks; ambiguous/unknown cases skip.
- Callback/closure-mutated state no longer causes false `false_pure_assertion`
  rejections.
- Prompt/audit guidance prohibits inferred constraints, parameter-derived
  side-effect counts, and ad-hoc argument reordering; ambiguous cases omit
  findings.
- Audit repair can drop unjustified bundled extra checks without weakening
  valid fixes.
- No task-specific names/phrases/domain heuristics in `harness/`; no fixture
  changes.
- Full CPU gates, 69/0 false-positive audit, quality ratchet, and line caps
  remain green; comparison sweep shows improvement without regressions.
