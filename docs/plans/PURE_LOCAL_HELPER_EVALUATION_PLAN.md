> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel runs. This page is an implementation plan/evidence note, not the canonical onboarding or operating rules.

# Plan: Pure Local Helper Evaluation for Generated-Test Contradiction Checks

## Motivation

Generated tests sometimes contain a test-local helper that computes a
reference value and also assert a manually written expected literal for the
same parametrized row.  Those two expectations can disagree even when both
look plausible in isolation.  The held-out H19 diamond row is one example:

```python
assert result == expected                       # ["a", "c", "b", "d"]
assert result == _reference_topo_sort(...)      # ["a", "b", "c", "d"]
```

The existing deterministic validator already tracks values asserted against
the same opaque result variable and emits `contradictory_result_assertions`
when two definite values differ.  The local helper call was skipped because
the bounded AST evaluator treats an `Import`/`ImportFrom` statement inside a
helper as unsupported.

This plan closes that gap with generic, public-only pure evaluation of
test-local helper calls.  The goal is to reject internally contradictory
tests before baseline execution, without treating the helper as an oracle and
without task-specific rules.

## Non-Goals

- Never execute the target implementation, contract package, filesystem,
  network, subprocesses, time/random APIs, or third-party modules.
- Never use `eval`, `exec`, or direct Python execution of generated code in
  the validator process.
- Never statically rewrite an expected literal to match a helper result.
  The diagnostic reports an internal inconsistency; recovery must reconcile
  against the public contract/invariant.
- Never modify held-out fixtures or add case-specific names/phrases to
  `harness/`.
- Do not replace the model audit or the separate local-class attribute guard.

## Detection Contract

A blocking `contradictory_result_assertions` finding is emitted only when all
of the following hold:

1. The same opaque result variable is compared with equality against two
   expressions for the same parametrized row.
2. At least one side is a call to a test-local pure helper (a function or
   simple helper class defined in the generated test module).
3. Both sides evaluate through the bounded pure interpreter to definite,
   concrete Python values (primitive scalars, `None`, `list`, `tuple`,
   `dict`, `set` of concrete values).
4. The two evaluated values differ under strict type-and-value comparison
   (`_same_value` semantics, with NaN/identity caveats skipped).
5. The helper passes the purity screen: only safe local definitions/builtins,
   supported AST operations, and allowlisted deterministic stdlib imports are
   used; no target calls, unknown names, dynamic attribute access, mutation of
   inputs, or unsupported constructs are reached.

Any `UNKNOWN`, unsupported AST node, unallowlisted import, definite/unknown
runtime error, resource limit, non-pure mutation, or unsupported value type
causes the check to skip silently rather than guess.

## Mitigations

| Risk | Existing / planned mitigation |
|---|---|
| **Input or global mutation** | Evaluate on a fresh isolated copy of each row/constant env; only copy JSON-like builtin values; snapshot inputs before/after and skip if the helper mutates arguments or globals. Never mutate `constants` or the next row. |
| **Nontermination / CPU DoS** | Keep bounded interpreter limits (`max_steps`, depth, iterable/comprehension size); add a per-test total step budget, row/evaluation caps, and a coarse wall-clock deadline checked by the evaluator; memoize by helper source + argument value; treat any limit as skip. |
| **Unsafe imports / arbitrary code** | New safe-import resolver with a strict deterministic stdlib allowlist; round-trip imported symbols as opaque tokens in phase 1 (unused imports do not abort evaluation; any use fails closed to `UNKNOWN`). Add explicit pure adapters only for selected helpers; never map imported callables to raw Python functions. Reject star/relative/third-party/target imports. |
| **Semantic mismatch with Python** | Keep only constructs with exact implemented semantics. Do not add approximate behavior. Add differential tests against Python for every supported adapter. Unsupported constructs fail closed. |
| **Nondeterminism** | Treat iteration over unordered sets/frozensets as non-deterministic unless the result is order-insensitive; avoid blocking on float formatting/NaN/-0.0 edge differences; no time/random/env. Deterministic evaluation order and stable diagnostics. |
| **Wrong helper treated as oracle** | Diagnostic reports both conflicting values and the helper expression, and frames the issue as an internal contradiction to reconcile with the public contract. Never automatically choose the helper's value or rewrite assertions. |
| **False positives / blocking valid tests** | Block only on exact equality-contradiction with both definite values; keep all unsupported cases as `UNKNOWN`/skip. Run the 69-probe false-positive audit, positive controls, all saved sweeps, and new synthetic regressions. |
| **Aliasing / identity semantics** | Deep-copy the row once per evaluation to preserve aliases inside that evaluation; skip inputs containing unresolved/custom objects, cycles, or references whose identity matters to the helper. |
| **Exceptions during validation** | Catch only explicit evaluator/pure exceptions; classify definite language exceptions as skip unless needed; never let a generated helper crash the validator. |
| **Performance / recovery-loop overhead** | Evaluation is AST-interpreted with hard caps; skip tests with no local helper calls or no result-equality assertions; cache helper outcomes; cap evaluations per test and per candidate; measure validation-time delta and keep it below a small budget. |
| **Leakage / test-blindness** | Input is only the generated test code plus public literal parametrize rows/constants. No workspace source, implementation, mutant, gold test, or baseline output is read. |
| **Line-cap / maintainability ratchet** | `pure_eval.py` is at 996/1000 lines. Put new allowlist/adapters and helper evaluation wrappers in new small modules, and extract an existing slice from `pure_eval.py` if a minimal hook pushes it over the cap. |

## Architecture

### New module: `harness/invariant/support/pure_imports.py`

Responsibilities:

- Classify `ast.Import` / `ast.ImportFrom` statements.
- Allow only deterministic stdlib modules in a small allowlist, initially
  including safe common helpers such as `collections`, `heapq`, `math`,
  `bisect`, `itertools`, and `string`.
- Bind imported names to lightweight opaque `PureImportedSymbol` markers in
  phase 1.  Accessing or calling a marker raises the existing unknown-path
  sentinel, so **unused** safe imports (like an unused `deque`) do not prevent
  evaluation of an otherwise pure helper, while any actual unsupported use is
  skipped.
- Provide an explicit adapter registry for functions/data structures that are
  later modeled exactly (for example minimal `collections.deque` and `heapq`
  behavior). Adapters validate argument types, use only concrete builtin data,
  and respect evaluator budgets.
- Return an explicit unsupported result for unknown, star, relative, or
  target imports.

### Updates to `harness/invariant/support/pure_eval.py`

- Replace the blanket import rejection in `exec_block` with a call to the
  safe-import resolver; bind returned values into the local function env.
- Extend module-level `evaluator_for_tree` to bind allowlisted safe imports
  similarly while leaving target imports unresolved/opaque.
- Add an optional deadline/step-budget field checked in `_step` if not placed
  in the wrapper; keep deterministic error behavior on exhaustion.
- Preserve `UNKNOWN`/`_UnknownPath` for all unsupported values and calls.
- Because `pure_eval.py` is near the 1000-line cap, move the existing safe
  module-attribute maps or another small helper slice into the new module if
  needed so the file stays within the ratchet.

### Updates to `harness/invariant/support/pure_assertion_checks.py`

- Keep the existing per-row loop and result-value tracking, but pass an
  isolated literal copy of `{constants, row}` to each evaluation.
- Record provenance alongside asserted result values (literal/known value vs
  local-helper evaluation) so the diagnostic can show both sides.
- Add a screen that only attempts local helper evaluation when an assertion
  compares an opaque result variable with a local-function/class call; skip
  assertions with unknown/mutated bindings.
- Detect argument mutation by comparing input snapshots after evaluation; if
  mutated, discard the evaluation and skip.
- Emit a `contradictory_result_assertions` diagnostic whose message includes:
  - the result variable name,
  - the parametrized input row,
  - both conflicting concrete values,
  - the local helper call expression,
  - wording that the test is internally inconsistent and must be resolved
    against the public contract/invariant.
- Enforce per-test evaluation count and total-step caps; deduplicate messages
  across rows/parameters.

### Integration points

No new public-validator call is required: `public_validator.py` already runs
`public_contract_checks.public_contract_conflict_problems`, which invokes
`_pure_assertion_conflicts`.  Verify the blocker flows through:

- `public_validator.py` blocking result and audit precheck
  (`_validation_blocker_set`),
- `static_recovery.py` compact diagnostics and recovery prompt,
- `tools/invariant_tests.py` static validation path where public checks are
  used.

## Implementation Phases

### Phase 1: Safe imports and isolation

1. Add `pure_imports.py` with allowlist classification, opaque imported-symbol
   markers, and unit tests.
2. Add minimal import binding in `pure_eval.py` and extract small helpers if
   needed to stay under the line cap.
3. Add isolated copy/snapshot helpers for literal row inputs and verify the
   evaluator cannot mutate across rows.

### Phase 2: Helper-contradiction detection

1. Extend `pure_assertion_checks` to evaluate local helper call sides in
   result-equality assertions under the new purity/budget screen.
2. Track value provenance and emit the generic diagnostic.
3. Add deterministic caps/memoization and ensure every unsupported path is
   fail-closed skip.

### Phase 3: Tests and regression validation

Add `tools/test_invariant_pure_local_helpers.py` and register it in
`tools/run_cpu_checks.py`. Cover synthetic neutral cases:

- **Positive controls**
  - Local helper returns a concrete list; one parametrized row's literal
    expectation disagrees with the helper -> blocked
    `contradictory_result_assertions`.
  - Same conflict via an explicit scalar/string helper -> blocked.
  - Public-validator integration returns the blocker and carries the
    diagnostic into compact recovery text.
- **Negative / no-false-positive controls**
  - Literal expectation matches the helper -> accepted.
  - Helper contains an unused allowlisted stdlib import -> still evaluated.
  - Helper calls a target/unknown function, uses an unsupported AST node,
    raises, exceeds step/depth limits, mutates its input, iterates a set in an
    order-sensitive way, or returns a custom/unknown value -> skipped.
  - Helper name is shadowed by a parameter/local assignment or helper is
    imported rather than local -> skipped.
  - Non-helper assertions and existing pure-evaluation rules retain current
    behavior.
- **Resource and mutation regressions**
  - Large `range`/loop/recursion stops within budget and returns skip.
  - Repeated rows do not leak mutated lists/dicts or change later results.
  - Determinism: repeated validation runs produce identical diagnostics.

### Phase 4: Offline replay and gates

1. Replay the new validator over saved generated/audited tests from completed
   held-out sweeps (no model calls):
   - the deliberately contradictory generated-test case must be flagged by
     public validation;
   - passing suites and the other held-out cases must have zero new
     helper-contradiction findings;
   - sweep without the known contradiction has zero findings.
2. Run `tools/run_cpu_checks.py --with-invariants`.
3. Run `buildchain/verify_public_validation_false_flags.py`; require 69/0.
4. Run the quality ratchet and onboarding docs tests.
5. Check validation-time delta on the replay corpus and keep the pure-helper
   budget bounded.
6. Only after CPU/offline gates pass, optionally run one full held-out sweep
   to verify static recovery produces corrected tests without changing
   fixtures.

## Acceptance Criteria

- Generic detection of a contradictory literal vs pure local helper call
  during public validation, with no held-out identifiers, fixture phrases, or
  task-specific branches in `harness/`.
- Zero new blockers on the existing false-positive audit (69/0) and on
  historical passing test suites in offline replay.
- All unsupported/dynamic/expensive helper cases fail closed by skipping.
- New CPU tests and full CPU gates green; quality ratchet green; onboard docs
  green.
- No target implementation execution and no mutation of validator/test data.

## Implementation Status (2026-12-31)

Implemented in `pure_imports.py`, `pure_runtime.py`, `pure_eval.py`,
`pure_assertion_checks.py`, and `tools/test_invariant_pure_local_helpers.py`
(24 synthetic tests). The known H19-style internally contradictory
parametrized row is now blocked
by public validation with `contradictory_result_assertions`; imported symbols
remain opaque until explicit exact adapters are added, and unsupported cases
skip. Offline replay found no new blockers on passing historical suites; the
only other hit was a different baseline-failing internal contradiction in an
older sweep. CPU gates, 69/0 false-positive audit, and quality ratchet pass.
