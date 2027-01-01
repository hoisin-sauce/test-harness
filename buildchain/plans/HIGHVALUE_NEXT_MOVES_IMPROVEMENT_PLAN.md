> **Onboarding/rules:** start with `ONBOARDING.md` (quickstart), `AGENTS.md`, `CODE_QUALITY.md`, and `HARNESS_MISTAKES.md`. This is a planning/evidence document, not the canonical operating rules.

# High-Value Sweep: Next Moves and In-Depth Improvement Plan

Status: planning document from read-only codebase and root-cause review. No harness code changed.

Inputs reviewed by four subagents:

- `buildchain/HIGHVALUE_NONSTRICT_AND_FAILURE_ROOT_CAUSES.md`
- `buildchain/plans/HIGH_VALUE_GENERIC_FIXES_PLAN.md`, `buildchain/plans/SPEEDUP_IMPLEMENTATION_PLAN.md`, `buildchain/plans/AUDIT_TIME_OPTIMIZATION_PLAN.md`, `buildchain/plans/GENERIC_BRANCH_ISOLATION_PLAN.md`, `buildchain/plans/GENERIC_SEMANTIC_DEFECT_FIX_PLAN.md`
- Current `harness/invariant/support/`, `harness/design/`, `harness/invariant/execution.py`, prompts, and design-bench pipeline
- CPU test registration and quality-ratchet constraints

All recommendations remain generic: no held-out IDs, package/symbol names, fixture phrases, or domain-shaped heuristics in `harness/`; held-out fixtures stay frozen; authoring stays public-only and test-blind in blind mode.

---

## 1. Executive Assessment

The codebase already contains much more deterministic validation, branch/obligation, pure-helper, guard, and recovery machinery than the raw root-cause list suggests. Several observed non-strict/failing outcomes are not caused by wholly missing checkers. They are caused by **wiring, severity policy, coverage scope, and enforcement gaps** on top of existing checkers:

| Finding | Where it currently happens | Consequence |
|---|---|---|
| Existing coverage obligations are downgraded after recovery exhaustion | `buildchain/design_heldout_bench.py:1418-1469` converts any blockers whose `severity == "coverage"` into warnings | H9 outer-container gap and H17 untested public method survived as non-strict outcomes |
| Post-audit postcheck reverts valid patches when new coverage debt appears | `buildchain/design_heldout_bench.py:1669-1717` reverts on any new `_audit_static_blocking` issue | H17’s three guard-approved patches were all reverted after audit because new coverage obligations surfaced |
| Raw parametrize schema errors can be repaired/masked before guard precheck sees them | `test_preprocess.py` preprocessing runs before `pytest_static`; `pytest_static.py` only warns on single-arg `(value, label)` rows | H4-style tuple rows passed static validation; H19 id mismatch reached the LLM guard instead of deterministic precheck |
| Guard rejection retry exists but is off by default | `test_audit.py:254,260` defaults retry flags to `0`; benchmark does not enable them | H3/H9/H18/H19/H22 rejection cases got no bounded minimal-correction retry |
| Guard row analysis scans unreachable conditionals and unrelated helpers | `revision_guard_checks._analyze_row` (`:424-656`) | H22-style false conflicts can cause deterministic/semantic precheck rejection of valid row corrections |
| Helper contradiction tracking only handles assigned result variables | `pure_assertion_checks.py:379-831` tracks `opaque_results` from `var = call(...)`; `deterministic_semantics.py:1595-1641` requires the other side to be a constant | H3/H22 direct-call assertions (`target(...) == expected`, `target(...) == helper(...)`) are not cross-checked |
| Exception-row grounding only models numeric scalars | `deterministic_semantics.py:1644-1702` `_simple_raises_domain` gates to int/float bounds | H20-style invented string/grammar bounds pass ungrounded |
| Tautology lint misses boolean absorbing forms | `deterministic_semantics.py:1047-1097` | `assert expr or True` (H9) survives as a no-op assertion |
| Validation obligations check existence, not isolation | `case_coverage.py` `_check_family`; `case_obligations.py` `iterable_kind_invalid` is warning severity; `case_coverage` accepts any dict/set/string negative | H9/H14/H18/H19 masked negatives can satisfy obligations without exercising the targeted validation branch |
| Container/pair schema extraction is incomplete | `constraint_model.container_schema` (`:276-371`) only extracts simple single-type pair elements from a limited phrase | H14/H19 named pair element/endpoint types do not always derive obligations |
| Public-behavior completeness is mostly metadata-level | `test_sizing.py:802-840`; `case_obligations._relevant_exports`; `invariant_contract.statement_obligations` | H17 had `remove` in contract/clauses/metadata but no test ever called it |
| Audit coverage is count-based, not assertion-site-based, and low coverage has no consequence | `audit_speedups.py` coverage counts; `test_audit.py` finish path | 0/24 or 7/23 reviewed assertions can still end as “0 findings, clean” |
| Selective audit can miss a negative-literal matrix | `audit_speedups.analyze_selective_reasons` tiered score | H20 had only `parametrized_cases` score 1 < threshold 2 despite a parametrized `pytest.raises` table |
| Mutation scoring excludes baseline-failing tests with no diagnostic visibility | `execution.validate_one` scores `good` tests only | One passing test can mask broad validation gaps (H20, H3, H22, H4, H13) |

### Priority conclusion

The next move should **not** start with a large new semantic system. It should first fix the severity/enforcement/wiring holes that currently discard or soften real findings, then extend the deterministic preflight/oracle and validation-isolation layer, then improve audit/guard feedback loops.

Highest expected leverage, in order:

1. Make deterministic, contract-grounded coverage blockers hard; stop post-audit coverage debt from reverting valid repairs.
2. Add direct-call/parametrized-row pure-helper and exception-row preflight plus raw parametrize schema and BoolOp tautology checks.
3. Add exercised-export/clause coverage and negative-branch isolation/partition templates with explicit scoping.
4. Improve audit confidence, selective triggers, and guard retry/splitting.
5. Add sanitized baseline triage and non-scoring mutation diagnostics.

---

## 2. Non-Negotiable Design Constraints

1. **Public-only authoring invariant.** Blind generation, semantic audit, revision, and guard must not receive held-out implementation source, baseline observed actual values, mutation data, or implementation tracebacks. Baseline failures must never be “fixed” by changing expected values to match observed output.
2. **Test-blind pre-freeze preflight.** Deterministic preflight may use public contract, public invariants/spec text, test AST, bounded pure local-helper evaluation, and parametrize metadata. It must not execute the target implementation in blind mode.
3. **Guard remains fail-closed.** Retrying a rejected patch means the revision model produces a new candidate which is revalidated and freshly guarded. The guard is never asked to approve an earlier verdict.
4. **Allowlisted severity model.** Separate `hard_blocking` obligations (explicit public predicates, malformed schemas, helper contradictions, required unexercised exports/clauses) from `advisory`/`coverage` hints (ambiguous prose, inferred templates, unresolved dynamic values). Never downgrade hard blockers on recovery exhaustion.
5. **Bounded deterministic behavior.** Reuse existing evaluator limits (`HelperEvalBudget`, pure-runtime caps), add per-suite/test/row budget caps, fail closed on unmodeled/ambiguous prose, and keep all new checks deterministic.
6. **Respect ratchets and caps.** New modules must be small (target <=1,000 physical lines; prefer 200-500), no broad `except Exception`; frozen modules (`prompts.py`, `deterministic_semantics.py`, `test_audit.py`, `case_coverage.py`, `static_recovery.py`, `audit_grounding.py`, `revision_guard_patch.py`) must not grow beyond baseline. Put new logic in new modules and make only thin integration edits.
7. **No fixture changes while a sweep runs; no held-out data in harness.** Validate new generic checks with synthetic tests and existing public false-positive suites before a fresh GPU sweep through `gpuq`.

---

## 3. Target Architecture

Add one always-on deterministic public preflight layer, one improved severity/gate policy, and better audit/guard/diagnostic loops.

```text
Generation / repair (existing static recovery)
  │
  ├─ HARD preflight (always on, public-only, deterministic)
  │   ├─ raw parametrize schema + safe normalization
  │   ├─ direct-call/row pure-helper oracle evaluation
  │   ├─ exception-row public-predicate grounding
  │   ├─ BoolOp/tautology/no-op assertion lint
  │   ├─ negative-branch isolation + partition obligations
  │   └─ exercised exported callable/clause coverage (static)
  │
  ├─ Existing semantic audit (selective, LLM)
  │   ├─ deterministic public lenses + assertion-site coverage inventory
  │   ├─ targeted completion pass only for unverified tests when below confidence gate
  │   └─ revision → structured rejection records → bounded retry / minimal subpatch
  │
  ├─ Guard/precheck (atomic candidate validation; suite-level checks diffed/feature-gated)
  │   └─ raw-schema + preflight blockers become deterministic rejection codes
  │
  └─ Freeze → baseline/mutation evaluation
      ├─ official scoring remains baseline-passing tests only (unchanged)
      ├─ sanitized baseline triage + optional test-local/public-evidence repair
      └─ non-scoring mutation diagnostics (coverage tie to failing tests; optional probe)
```

### Key policy gates

- **Only hard blockers can fail a suite gate or trigger non-strict repair obligations.** Soft/advisory coverage hints remain warnings and do not revert accepted behavior fixes.
- **`public_validator.validate_public_tests` becomes the single always-on composite gate** (`harness/invariant/support/public_validator.py:15`), adding new additive result keys while preserving existing keys and messages.
- **Audit remains selective/LLM for semantic interpretation**; deterministic lenses and coverage confidence run regardless of whether LLM audit is selected.
- **Baseline triage is post-evaluation and sanitized.** It may repair test-local structural defects (malformed parametrize/helper crash) or apply findings already grounded in public evidence; it may not infer assertions from implementation outputs.

---

## 4. Phase 0: High-Leverage Integrity and Enforcement Fixes

These are small-to-medium changes with disproportionate impact and low modeling risk. They should land before large new preflight modules.

### 0.1 Hard vs soft blocker policy

Files/functions:

- `harness/invariant/support/case_coverage.py` / `case_obligations.py` issue construction
- `harness/invariant/support/static_recovery.py` `_COVERAGE_RULES`, `coverage_only_blockers`
- `buildchain/design_heldout_bench.py:1418-1469` coverage-only fallback
- `buildchain/design_heldout_bench.py:875` `_audit_static_blocking` and `:1669-1717` post-audit revert

Design:

- Add an explicit issue classification, e.g. `severity="blocking"`/`hard_blocking=True` versus `severity="coverage"`/`advisory=True` (preserve existing `severity="coverage"` for advisory compatibility).
- **Hard** issues include:
  - explicit validation obligations derived from explicit public rules (outer-container negative, pair element/endpoint types, fixed-format separator positions, boundary-threshold obligations once derived from explicit formulas);
  - unexercised required public callable/clause;
  - malformed parametrize schema, helper/literal contradiction, ungrounded exception row, tautology;
  - raw structural/spec blockers.
- **Soft/advisory** issues include:
  - inferred/metadata hints, ambiguous prose obligations, unresolved dynamic rows, optional coverage suggestions.
- Change the recovery-exhaustion fallback to downgrade only **soft** issues. If hard issues remain after bounded recovery, the suite fails the static gate (or enters a hard-recovery round), rather than silently passing non-strict.
- Change post-audit postcheck to filter new `severity=="coverage"`/soft issues out of `new_issues` for revert decisions. New hard blockers still revert the offending test(s). Record residual coverage debt in audit metadata instead of reverting valid patches.
- Add tests:
  - a suite with an explicit hidden-gap obligation fails static gate (not downgraded);
  - an audit patch that introduces a soft coverage issue stays applied and records debt;
  - an audit patch that introduces a hard blocker reverts;
  - H17-style scenario: guard-approved patch is not reverted merely because new coverage obligations appear.

### 0.2 Raw parametrize schema and safe normalization

Files:

- `harness/invariant/support/pytest_static.py` `_parametrize_problems`
- `harness/invariant/support/test_preprocess.py` `repair_parametrize_ids` / `preprocess_public_tests`
- `harness/design/test_audit.py` `_validation_blocker_set` / guard precheck

Design:

- Add `parametrize_schema.py` (or small functions called by `pytest_static`) with strict checks:
  - single-argname `(value, label)` rows with literal `ids` that match labels: blocking `parametrize_row_label_tuple` (unambiguous shape) instead of advisory warning;
  - `pytest.param` arity for single argname;
  - declared argnames must exist in test function signature;
  - existing ids count/duplicate/shape checks remain;
  - keep ambiguous single-arg tuple values allowed when no `ids`/contract conflict exists (false-positive test required).
- Add safe deterministic normalization in `test_preprocess.preprocess_public_tests` before `repair_parametrize_ids`: unwrap single-arg rows only when every row is `(value, literal_label)` and labels exactly match values supplied in `ids` (or unambiguous unique string labels with no contract type conflict). Record changed metadata.
- Ensure guard precheck runs raw `pytest_static` schema diff against original candidate code in addition to `validate_public_tests` (so preprocessing cannot hide newly introduced schema errors). Use raw schema diagnostics for deterministic precheck rejection/retry.
- Tests: malformed `(value,label)` with single argname blocks or safely normalizes; legitimate tuple-valued rows pass; `pytest.param` arity, missing signature argname, ids mismatch; raw guard precheck catches newly added id mismatch.

### 0.3 Boolean tautology extension

Files:

- `harness/invariant/support/deterministic_semantics.py` `_tautology_issues` (thin delegate or small addition)
- optionally extract `assertion_lint.py` so frozen module does not grow

Design:

- Detect side-effect-free `Or` with a truthy constant operand (`expr or True`) as tautological/blocking.
- Detect `And` with a falsy constant operand (`expr and False`) as dead/blocking; truthy const in `And` and falsy const in `Or` as no-op warnings.
- Preserve existing side-effect guard so expressions with calls/subscripts are not flagged; do not flag intentional `assert False` sentinels differently from current behavior.
- Tests for `or True`, nested BoolOp, constant-only comparisons, side-effecting expressions left alone.

### 0.4 Selective audit trigger for negative literal matrices

Files:

- `harness/design/audit_speedups.py` `analyze_selective_reasons`
- `buildchain/design_heldout_bench.py` audit selection wiring

Design:

- Add generic AST structural trigger `raises_literal_matrix` (or `negative_parametrized_matrix`) when a test contains a `pytest.raises` / exception-checking context inside a parametrized test or loop over a literal table with multiple rows. Treat it as one structural signal so H20-like cases cross the tiered threshold.
- Keep cost control: only structural AST features, no extra LLM call unless audit selects the suite; do not make `always` audit.
- Add test ensuring H20-shaped synthetic suite selects audit and simple single non-parametrized raises does not over-trigger.

---

## 5. Phase 1: Deterministic Preflight Oracle, Schema, and Grounding

Goal: catch all five baseline-failure classes before freeze, public-only.

### 5.1 Shared pure-call oracle and direct-call contradiction checks

New module target: `harness/invariant/support/preflight_oracle.py` (or `pure_call_consistency.py`), reusing `pure_imports.py` (`HelperEvalBudget`, `evaluate_helper_expression`, `clone_literal_pair`, concrete rendering), `pure_eval.py`, and `pure_runtime.py`.

Responsibilities:

1. **Row extraction API** (`parametrize_rows`):
   - single-string and tuple/list argnames, `argnames=`/`value=`, literal rows, `pytest.param(value, id=...)`, module constants, bounded simple comprehensions.
   - Preserve row indices and structured diagnostics; do not silently treat unparsable rows as absent coverage.
2. **Call-key canonicalization**:
   - Resolve callee identity (imported/module-qualified function or class method, local helper) and concrete evaluated arguments per row.
   - Symbolic target calls are not executed; only arguments, local pure helpers, and pure reference models are evaluated.
3. **Oracle conflict evaluation**:
   - Support assigned results (`x = target(...)`; `x == expected`), direct call comparisons (`target(...) == expected`, `target(...) == helper(...)`), and loop/parametrized rows.
   - Compare literal expectations and local pure-helper outputs for the same call key/row. Emit row-level contradiction with call, rendered row values, conflicting values, and line/source excerpt.
   - Detect multiplicity/dedup disagreements conservatively when a helper preserves duplicates but an assertion expects a deduplicated derivative (`list(set(...))`/seen-set) for the same row, only when values are concretely evaluable.
   - Skip stateful method calls on mutable objects here (handled separately/later), non-concrete values, unordered iteration, helper mutation, and budget exhaustion.
4. **Shared use by guard/audit grounding**:
   - Route `audit_grounding._helper_oracle`/`validate_finding_expected_values` and `revision_guard_checks` row checks through the same row/call-key evaluator instead of maintaining a second partial oracle.
   - Fix guard row analysis to prune assertions unreachable for a given condition via existing `_condition_active` and bind helpers to the target assertion/row (prevents H22-style false `[]` conflicts from conditional empty-case assertions and unrelated helpers).
5. **Integration**:
   - Call from `public_contract_checks.public_contract_conflict_problems` / `public_validator.validate_public_tests`.
   - Feed structured diagnostics into `static_recovery` (`row_index`, `call`, `expected`, `actual`, `conflicting_values`, `clause`, `oracle`); update `_compact_issue`/recovery hints to preserve them.
   - Keep existing `pure_assertion_checks` API compatible; delegate or dedupe by `(test, rule, message)`.
6. **Tests**:
   - Direct-call helper/literal contradiction in parametrized rows (H3/H22 shapes), matching rows pass, assigned-variable variant still works, row-variable expected values evaluated, side-effect/stateful cases skipped, helper mutation/unordered/budget cases fail closed.
   - Guard row analysis accepts valid added literal rows with conditional empty-case assertion and rejects genuine conflicts.

### 5.2 Exception-row spec grounding

New module target: `harness/invariant/support/validation_grounding.py`, using shared `public_predicates.py` types.

Responsibilities:

- Build a typed `ValidationDomain` from public contract fields and invariant/statement text for each relevant export/parameter:
  - type/not-bool/container/element/arity;
  - numeric bounds/integrality;
  - length bounds/exact length, non-empty, charset/ASCII-digit/whitespace/leading-zero;
  - explicit fixed-format structural rules;
  - explicit raises/rejection clauses and documented exception names.
- For each concrete raises-context row, compute violated predicates. A row is grounded iff it violates at least one explicit rejection predicate.
- If all modeled predicates are satisfied and public text has no unparsed rejection clauses → blocking `ungrounded_exception_row`/`invented_invalid_input_bound` with row and clause evidence.
- If public prose clearly authorizes rejection but predicates are unparseable/partial → advisory `ambiguous_validation_contract` warning only; never invent bounds or block on unmodeled prose.
- Replace `_simple_raises_domain` numeric-only gate with this predicate domain while keeping existing numeric tests compatible.
- Extend `constraint_model.container_schema` pair extraction for named pair fields and explicit endpoint/element types across the full descriptor/statement (fixing H14/H19 gap), but only with explicit parse evidence.
- Tests: valid string grammar value in raises context blocks; explicit length/charset/bound violation passes grounding; unmodeled prose warns only; numeric/container cases preserved; no generated upper bound for unconstrained grammar.

### 5.3 State/model arithmetic support (scoped, not a heuristic linter)

Goal: handle H13-style manual state arithmetic without fixture/domain heuristics.

- **P0:** Reuse pure local reference model classes/helpers through `pure_eval` when a test defines a test-local model: simulate the literal operation sequence and compare observer/branch expectations to model-computed state where concrete. Emit `state_model_disagreement` only with concrete model evaluation.
- **P1:** Parse explicit linear state relations/formulas from structured contract rules or explicit public text (e.g., an observer equals a constructor parameter minus count, and stated mutator effect), and check branch preconditions/observer arithmetic only when fully parseable. This is higher risk; keep advisory until false-positive corpus passes.
- **Do not** infer state semantics from method names, symbols, comments, or domain words; if no model/relation is available, emit `stateful_oracle_unavailable` warning/advisory only.
- Prompt/audit lens guidance: derive stateful branch expectations from operation sequences/reference model, never from branch comments; maintain a state counter in test code.

### 5.4 Composite preflight orchestrator

New module: `harness/invariant/support/test_preflight.py`.

- Runs deterministic checks in stable order (schema/raw schema policy, assertion lint, oracle/helper consistency, validation grounding, state/model checks where scoped).
- Returns `{ok, blocking, warnings, findings, stats, rules}` with structured, JSON-safe diagnostics and deterministic sorting.
- `public_validator.validate_public_tests` calls it and includes additive `"preflight"` result key.
- Static recovery messages include exact row/call/clause evidence and minimal-repair instructions; recovery exhaustion fails closed for hard blockers.
- Prompt updates via compact prompt/card modules (avoid growing frozen `prompts.py`): every negative row must violate a stated public rule; every literal row must agree with a local reference helper; use raw parametrize values or `pytest.param`; no `or True` assertions.
- Audit/guard precheck inherit preflight blockers automatically through `validate_public_tests`; audit patch postcheck reverts only hard new regressions.

---

## 6. Phase 2: Validation Isolation, Partition Coverage, and Exercised-Behavior Gates

This phase fixes the remaining non-strict roots. It is larger and should be implemented in small generic increments with false-positive tests before hard promotion.

### 6.1 Public predicate and observation foundation

New modules:

- `harness/invariant/support/public_predicates.py`
  - closed enum of generic predicate kinds (types/containers/arity, length/charset, fixed format, numeric bounds, explicit relation/aggregate/graph-order/state-threshold specs);
  - conservative extraction from contract parameters/raises/behavior and invariant clauses;
  - evaluation returning `True/False/None` (undecidable), with fail-closed behavior on unmodeled prose;
  - fixed-format parser for explicit templates/literal-separator patterns and explicit position/range wording;
  - scope token list only generic structural/mathematical terms (type names, digit/letter/whitespace, equal/adjacent/ordered, sum/total/zero/negative, separator/position/format, pair/element/row/container, before/after/precedes), no domain nouns.
- `harness/invariant/support/test_observations.py`
  - shared bounded resolver for call observations per test/row: resolved symbol, concrete param values, unresolved flags, raises context, linked assertion lines, metadata claims (copied but not trusted);
  - reuse existing `deterministic_semantics`/`case_coverage` import/instance resolution rather than duplicating.
- `harness/invariant/support/negative_isolation.py`
  - compute violated predicate sets for negative observations;
  - emit `masked_negative` when target predicate is only exercised jointly with other predicates; `missing_predicate_negative` when none; skip unresolved/ambiguous or logically subsumed cases (warning only);
  - synthesize single-violation candidate values from resolved positive examples or explicit format specs; self-validate candidates through the same evaluator before reporting;
  - include suggested values in recovery diagnostics, but let the generator/repair model write the test/assertion (no auto-inserting arbitrary code except narrow deterministic schema repair).

Important validation-isolation semantics:

- Treat nested structural requirements as conjuncts: a wrong outer container that also makes elements invalid violates both `container_outer` and inner shape predicates, so it does not isolate outer-container validation.
- Isolation examples: tuple-of-valid-rows for list-only outer; iterator/set of valid pairs for list/tuple-or-tuple contracts; equal-width string/bytes row for row-type check; unhashable non-string endpoint for endpoint-string check; fixed-format digit string with wrong separator position while all other slots valid.
- Strengthen existing `case_coverage._iterable_kind_invalid` satisfaction: require contained elements valid under schema; adjust `case_obligations` severity for explicit rejection requirements to hard (with advisory fallback only for ambiguous rules).

### 6.2 Generic partition templates and obligations

New module: `harness/invariant/support/partition_templates.py` (split if near cap).

Integrate with `case_obligations.derive_case_obligations`, `case_coverage._check_family`, `test_sizing._CASE_COVER_KINDS`, contract cards.

Templates and scoping:

1. **Fixed-format/separator positions** — derive only when explicit format/separator/position/numeric-range cues parse cleanly. Require isolating negatives for wrong length, separator position/character, per-slot charset, out-of-range component, optional affix/whitespace/sign. Check via predicate evaluator that each negative violates only target predicate.
2. **Container/row/element/endpoint types** — per-class negatives (outer container, row type equal width, element type incl. scalar/container/unhashable, pair arity/type). Hard when contract explicitly rejects; advisory otherwise.
3. **Relation-neighbor boundaries** — derive only when public rule explicitly concerns equality/identity/grouping/adjacency/dedup/compare over strings/elements. Require boundary pairs distinguishing exact equality from casefold/strip/Unicode normalization/ASCII-vs-non-ASCII when those alternatives match the public text context. Keep adjacency requirement only if rule says adjacent/consecutive/run. Start advisory or validate against 69/0 false-positive corpus before hard.
4. **Aggregation/cancellation** — derive only when public text explicitly states sum/total/aggregate plus zero/negative/cancellation/retention semantics. Require mixed-sign cancellation group summing to zero and linked assertion that zero-result key/total is retained; also negative-only/empty/duplicate-key cases as stated.
5. **Graph ordering / indegree** — derive only when public rule explicitly mentions ordering/precedence/before-after/dependency over 2-element pairs. Require fan-in indegree >=2/diamond graph, multiple sources/isolated nodes, cycle only when stated; catches indegree increment and release premature mutations. Endpoint-type negative handled by container/element template.
6. **Numeric/state threshold transitions** — derive boundary below/at/above from explicit bounds; derive state transition obligations only when clause explicitly states capacity/count/threshold state effects/formulas. Otherwise prompt/audit guidance only; never infer from method names.
7. **Existing defaults/empty/ordering obligations** — keep; ensure new families integrate with existing metadata and coverage checks.

### 6.3 Exercised export/clause coverage gate

New module: `harness/invariant/support/exercised_coverage.py`.

- Build export index from contract: every public callable function/method (non-underscore), class methods, behavior/raises items, invariant statement clauses mapped to owning exports.
- Build static call evidence using `test_observations`:
  - resolve imports, aliases, instantiations, instance method calls, literal `getattr`;
  - count a call only if linked to an assertion/raises/state observation; track uncertain dynamic resolution as warning;
  - metadata `covers`/`intent` is a claim, not evidence.
- Emit hard `unexercised_export` / `unexercised_clause` / `unexercised_raises` when required public behavior has no linked call, regardless of metadata. Emit `clause_metadata_gap` warning when code exists but metadata is missing, with guidance to annotate existing test rather than duplicate.
- Runtime merge (when implementation workspace is available):
  - preserve per-test executed lines from `execution.run_pytest_with_coverage`;
  - map executed lines to public callable spans via implementation AST;
  - verify tested export/clause actually executed and assertion line executed;
  - baseline-failing test execution recorded as diagnostic only, never satisfies gate;
  - in blind pre-freeze, runtime check unavailable—static exercised gate is authoritative; runtime result is evaluation/diagnostic telemetry only. Do not leak implementation source into generation prompts.
- Add compact required-export/clause card to prompt/cards (via new prompt module or contract card; not frozen prompts.py if at cap).

### 6.4 Gate integration details

- `public_validator.py` calls negative isolation, partition coverage, exercised coverage; returns additive keys (`negative_isolation`, `partition_coverage`, `exercised_coverage`).
- Single-candidate guard precheck (`test_audit._precheck_candidate` / `_validation_blocker_set`) must disable suite-level partition/exercised/coverage checks or compute only deltas against the original suite, so patching one test is not rejected for not covering unrelated exports. Whole-suite post-audit postcheck handles new hard blockers.
- `static_recovery._COVERAGE_RULES` / diagnostics include new rule IDs and structured fields; allow a bounded second coverage recovery round if needed (`_DEFAULT_COVERAGE_ROUNDS` 1→2 env-overridable), but hard blockers never downgrade.
- Keep `case_obligations` `MAX_OBLIGATIONS` controlled; if merging partition obligations under same cap, prioritize explicit/hard obligations and avoid flooding prompts.
- Prompt/audit cards: derivative hints can be included via new `partition_guidance.py` (register prompt hygiene/test lists); avoid editing frozen prompt files unless string-only within cap.

---

## 7. Phase 3: Audit Confidence, Guard Feedback Loop, and Repair

### 7.1 Assertion-site inventory and coverage confidence gate

New module target: `harness/design/audit_coverage.py` (or small functions in `audit_speedups` if space).

- Build per-test static assertion/raises/helper assertion site inventory with line IDs.
- Reconcile model-reported checked assertions to actual sites (normalized AST/text matching, bounded fallback); dedupe repeated reports, cap per test; unmatched reports flagged; a site counts once; uncertain status not verified.
- Compute `assertion_coverage_ratio` per suite and audit confidence status:
  - `clean`: coverage above gate, no hard lens findings, no unresolved high-risk tests;
  - `findings`: accepted findings exist;
  - `inconclusive`: zero findings but coverage below threshold/parse failure/unresolved high-risk tests;
  - `not_run`: audit skipped.
- Below gate: at most one targeted completion pass containing only unverified tests (reuse existing targeted pass selection; currently flag-gated), then mark inconclusive if still low. Never loop full passes; never synthesize a defect finding solely because coverage is low. Low coverage is a confidence gate/trigger, not a test failure.
- Add additive audit metadata fields; preserve existing counts/keys.

### 7.2 Deterministic public audit lenses

New module target: `harness/design/audit_lenses.py` or reuse deterministic validator results.

- Always-on deterministic checks regardless of selective LLM audit:
  - existing `deterministic_semantics` (including BoolOp tautology), `secondary_assertion_checks`, pure-call oracle contradictions, raw pytest schema diagnostics, public grounding issues;
  - those are surfaced as findings/diagnostics before/without LLM call.
- Advisory lenses (unreferenced public symbols, obligation gaps, low coverage) trigger review/reporting; only concrete proof issues enter revision.
- Do not wiring `audit_grounding.ground_findings` wholesale (prior evidence showed valid findings dropped). Wire targeted expected-value conflict validation and missing-test claim verification only where structured evidence exists (call/row observations); preserve fail-closed semantics.
- Prompt additions minimal; reuse `semantic_defect_guidance`, `branch_audit`, new partition card.

### 7.3 Structured guard rejection records and bounded retry

Files:

- `test_audit.py` (`run_test_audit`, `_precheck_candidate`, `_guard_decisions`, `_revision_repair_messages`)
- `revision_guard_checks.py`, `revision_guard_patch.py` (guard semantics unchanged)
- new `harness/design/patch_review.py` optionally to extract shared patch-review pipeline used by audit and post-baseline repair

Design:

- Add structured rejection metadata alongside existing human-readable `reason`: stage (`prepare|structural|precheck|guard`), code (`no_change`, `duplicate`, `target_scope`, `syntax_or_structure`, `invalid_derivation`, `missing_public_quote`, `unsupported_expectation`, `unauthorized_removal`, `weakening`, `test_local_error`, `guard_error`, `guard_uncertain`, `budget_exhausted`), retriable flag, finding IDs, scope, rejected AST hash.
- Retriable subset only: syntax/structure, test-local helper crash, invalid derivation/missing quote/unsupported expectation where minimal removal/correction is possible. Not retriable by default: unauthorized removal/weakening/target scope/no-change/duplicate/guard uncertainty.
- Optional guard `rejection_code` field in guard JSON with deterministic fallback classifier; preserve existing scoring/metrics keys.
- Retry sequence per round:
  1. safe deterministic subpatch extraction;
  2. at most one minimal-scope revision retry per rejected test/signature;
  3. fresh full guard on retry candidate (never feed old verdict to guard; retry feedback goes only to revision model);
  4. stop on AST-identical candidate, repeated rejection signature, budget/no-progress, or total candidate cap (e.g. 3 retries, 1 round).
- Enable retry in benchmark only after A/B cost/quality check (`DESIGN_HELDOUT_TEST_AUDIT_REJECTION_RETRY` currently default `0`; keep default off until tests/A-B show benefit; use env in sweep config).

### 7.4 Finding-scoped minimal subpatch extraction

New module: `harness/design/guard_subpatch.py` (reuse AST helpers from `revision_guard_patch.py`; do not grow near-cap file).

- Only split syntactically independent operations in test bodies/decorators:
  - `replace_row`, `add_row`, `remove_row`, `add_assertion`, `remove_assertion`, `replace_expected_literal`;
  - no splitting helper changes from callers, control-flow changes from contained assertions, or dependent operations (keep atomic).
- Build one candidate per operation against original test code; sanitize with existing scope/authorization rules:
  - removals only if exact original row/assertion authorized by a cited public finding (`spec_true_breaks_tests`/authorized_removals); never infer authorization from “makes patch pass”;
  - each split candidate must pass prepare/precheck and fresh full guard if behavior changes;
  - at most one replacement per test per round; if multiple subpatches for same test are approved, recompute combined test and re-guard combined result.
- This recovers valid minimal row corrections/removal of proven tautology from unsafe bundled patches while preserving fail-closed rejection of unsupported edits.

### 7.5 Guard row-analysis correctness

Fix before enabling retry/splitting:

- `revision_guard_checks._analyze_row` should account for enclosing `if`/conditionals (reuse `_condition_active`) so row expectations inside conditionals not active for that row are ignored.
- Bind local helpers used by the assertion/call under analysis; don't evaluate every local helper in the module and compare to row parameters.
- Distinguish input vs expected parameters using assertion-side binding; keep fail-closed on real conflicts.
- Add synthetic regression tests (conditional empty case, helper binding, legitimate tuple values, mixed expected params).

### 7.6 Baseline-failure triage and sanitized repair

New module target: `harness/design/baseline_triage.py`; wire in `design_heldout_bench.run_case` after `validate_one` regardless of audit selection.

- Always run deterministic baseline triage on failures; classify route:
  - `structural_local`: malformed parametrize/schema/helper/syntax crash → safe deterministic/public repair candidate allowed;
  - `public_lens`: only if a pre-existing public grounded finding identifies the defect; repair must pass guard;
  - `no_public_evidence`: report only—never rewrite expected values from observed implementation results;
  - `retry_later`: timeouts/flaky.
- Sanitized feedback only: failing test name, failure kind, test-local line/excerpt, local error class, public spec quote. Never include implementation frame/source, observed actual value, mutation description, or baseline output in model-facing repair.
- One repair round + one re-evaluation max; record `baseline_triage`, `post_baseline_repair`, provenance. Initial rollout: deterministic/public-lens repair on, model-based post-baseline repair off until A/B.
- Priority ranking: pre-audit findings rank correctness/strictness (`spec_true_breaks_tests`, deterministic defects) before coverage additions; baseline triage only prioritizes existing public findings for failing tests, never creates a finding by itself.

---

## 8. Phase 4: Diagnostic Mutation Visibility

Credit: keep official scoring unchanged (baseline-passing tests only). Add diagnostics only.

New module: `harness/invariant/support/mutation_diagnostics.py`; integrate in `execution.validate_one`.

- Official `valid_mutants`, `caught_mutants`, `mutation_score`, verdict computed exactly as today before diagnostics.
- For baseline-failing tests (bounded cap e.g. 8, coverage timeout):
  - collect per-test executed-line coverage from failing runs (existing coverage runner can return lines even on failure);
  - map surviving mutants’ target line edits (`mut["edits"]`) to lines executed by baseline-failing tests;
  - report `mutation_diagnostics`: survivors, `covered_by_baseline_failing` test names, excluded failing tests count, `mutation_score` unchanged.
- Optional deep failure-difference probe off by default (flag + tight cap): classify `unchanged_failure`, `failure_changed`, `passes_on_mutant`; never label as caught or change score.
- Never pass mutation diagnostics to audit/revision/guard/prompts.
- Report fields in per-case report + benchmark summary metrics (diagnostic survivors, tied survivors, failed-only coverage).
- Tests ensure official score identical with diagnostics on/off, failing tests never enter `good`/caught counts, caps/timeouts honored, no leakage into prompt builders.

---

## 9. Suggested Module and File Change Map

### New modules (proposed; keep <=1,000 lines, no broad catches)

| Module | Phase | Responsibility |
|---|---|---|
| `harness/invariant/support/preflight_oracle.py` | 1 | Row extraction, call-key canonicalization, bounded direct-call/parametrize helper oracle, structured diagnostics |
| `harness/invariant/support/parametrize_schema.py` | 0/1 | Strict pytest parametrize schema checks / safe unwrap predicate (wired through `pytest_static`/`test_preprocess`) |
| `harness/invariant/support/assertion_lint.py` | 0/1 | Tautology/BoolOp/no-op lint delegated from deterministic semantics/quality |
| `harness/invariant/support/validation_grounding.py` | 1 | Exception-row grounding against typed public validation predicates; invented-bound detection |
| `harness/invariant/support/public_predicates.py` | 1/2 | Typed predicate model/evaluation; conservative fixed-format/relation/aggregate/graph/state parsers |
| `harness/invariant/support/test_preflight.py` | 1 | Composite deterministic preflight orchestrator and recovery hints |
| `harness/invariant/support/test_observations.py` | 2 | Shared bounded call/row/assertion observation resolver |
| `harness/invariant/support/negative_isolation.py` | 2 | Masked-negative detection and single-violation suggestion synthesis |
| `harness/invariant/support/partition_templates.py` | 2 | Generic partition obligations/checkers (fixed-format, relation, aggregate, graph, threshold) |
| `harness/invariant/support/exercised_coverage.py` | 2 | Required export/clause index, static linked-call/assertion evidence, optional runtime merge |
| `harness/design/audit_coverage.py` | 3 | Assertion-site inventory, reconciliation, audit confidence gate |
| `harness/design/audit_lenses.py` | 3 | Deterministic public lens registry / surfacing |
| `harness/design/guard_subpatch.py` | 3 | Finding-scoped minimal subpatch extraction |
| `harness/design/patch_review.py` | 3 | Shared prepare/split/precheck/guard/retry pipeline (audit + post-baseline repair) |
| `harness/design/baseline_triage.py` | 3 | Sanitized failure classification/routing/report |
| `harness/invariant/support/mutation_diagnostics.py` | 4 | Non-scoring survivor-to-failing-test coverage tie / optional probe |

### Existing files with minimal integration edits

- `harness/invariant/support/public_validator.py`: compose `test_preflight`, negative isolation, partition, exercised coverage; add additive keys.
- `harness/invariant/support/pytest_static.py` / `test_preprocess.py`: delegate strict schema checks, safe label unwrap, raw schema entry point.
- `harness/invariant/support/deterministic_semantics.py`: delegate tautology/helper wrapper to new modules; keep existing API; do not grow frozen cap.
- `harness/invariant/support/case_obligations.py`, `case_coverage.py`, `constraint_model.py`, `test_sizing.py`: derive/evaluate new families via new modules; tighten pair element extraction and isolation checks; add `_CASE_COVER_KINDS`.
- `harness/invariant/support/static_recovery.py`: preserve structured diagnostics fields, new rule IDs/hints, bounded coverage rounds; stay within line cap.
- `harness/design/test_audit.py`: thin wiring for audit coverage confidence, deterministic lenses, structured rejection/retry, candidate feature-gating, guard condition/helper fixes; keep below cap.
- `harness/design/revision_guard_checks.py`: condition pruning/helper binding/raw schema precheck; avoid growing patch file.
- `harness/design/audit_grounding.py`: reuse shared oracle/predicate helpers with targeted wiring only.
- `harness/invariant/execution.py`: preserve per-test coverage maps, record failure origin, attach mutation diagnostics; official scoring unchanged.
- `buildchain/design_heldout_bench.py`: hard/soft severity gate change, post-audit revert filter, audit trigger/prompt cards, baseline triage orchestration, report additions.
- `buildchain/bench_full_suite_parallel.py`: optionally enable retry flags for A/B, aggregate new metrics.
- `harness/invariant/prompts.py`: avoid growth; route new guidance via compact prompt modules/cards; register prompt hygiene list if new module.
- Docs: update `HARNESS_MISTAKES.md` with failure classes/rules; update relevant plan/onboarding docs if architecture/workflow changes.

### Frozen/line-cap watchlist

From subagent review and `harness/quality_ratchet.py`:

- `prompts.py` at/near cap — avoid line additions; put guidance in new card/prompt module or existing strings.
- `deterministic_semantics.py` near/over frozen baseline — delegate new checks out.
- `test_audit.py`, `case_coverage.py`, `static_recovery.py`, `audit_grounding.py`, `audit_speedups.py`, `revision_guard_patch.py` — little/no headroom; keep only thin wiring edits.
- New modules start at zero broad-exception baseline and must remain <=1,000 physical lines.

---

## 10. Verification and Rollout Plan

### 10.1 Unit/regression tests (model-free CPU)

Add synthetic generic tests (no held-out IDs/names/domain terms):

1. `tools/test_invariant_preflight_oracle.py`: direct-call helper/literal contradictions, parametrized/loop rows, matching rows pass, stateful/dynamic/unordered/mutation/budget skips, shared guard/audit oracle behavior, condition-pruned guard rows.
2. `tools/test_invariant_preflight_schema.py`: single-arg `(value,label)` with ids blocked/safely unwrapped, legitimate tuple values pass, `pytest.param` arity, missing signature argname, ids mismatch; raw guard precheck catches new schema error after preprocessing.
3. `tools/test_invariant_preflight_grounding.py`: string grammar valid input in raises context blocks, explicit predicate violation grounded, unmodeled prose warning only, numeric/container compatibility, no invented bounds.
4. `tools/test_invariant_preflight_assertions.py`: `expr or True`, `expr and False`, side-effect guard; existing tautology behavior preserved.
5. `tools/test_invariant_preflight_state.py`: pure local model simulation match/mismatch, contract explicit state relation branch conflict, unmodeled stateful tests skipped/advisory.
6. `tools/test_invariant_negative_isolation.py`: outer-container/row/element/endpoint masked cases and isolating witnesses; multi-param isolation; fixed-format separator; self-check/subsumption/unresolved cases.
7. `tools/test_invariant_partition_templates.py`: relation-neighbor case boundary, zero-sum cancellation retention, graph fan-in, numeric thresholds, ambiguous prose yields nothing, caps/determinism.
8. `tools/test_invariant_exercised_coverage.py`: untested public method blocks, linked call+assertion satisfies, metadata-only fails, clause mapping/raises, aliases/instances, runtime merge with baseline-failing diagnostic only.
9. `tools/test_invariant_audit_coverage.py`: assertion-site inventory/reconciliation, over-reporting doesn't satisfy gaps, below gate → inconclusive + one targeted completion pass, deterministic lens surfacing, no synthetic defect from low coverage alone.
10. Extend guard/audit tests: structured rejection codes, bounded retry behavior, no retry for non-retriable codes, fresh guard review, subpatch extraction authorization/dependency safety, mixed patch minimal correction.
11. Extend recovery/gate tests: hard blocker not downgraded on exhaustion, post-audit soft debt doesn't revert, hard new blocker reverts, static recovery round cap.
12. `tools/test_invariant_baseline_triage.py` / `mutation_diagnostics.py`: routes, sanitized envelope (no implementation actuals), one repair round, official score unchanged, caps/timeouts, no leakage into prompts.
13. False-positive regressions in `tools/test_public_validation_false_positive_regressions.py` for valid tuple values, unmodeled prose, dynamic loops/comprehensions, legitimate helpers with conditional raises, stateful tests without model.

Register new test files in `tools/run_cpu_checks.py` (`INVARIANT_TESTS` or `CORE_TESTS`), update prompt hygiene `BLIND_PROMPT_MODULES` if adding prompt module, ensure `test_cpu_checks_manifest.py`/self-test manifests remain green.

### 10.2 Required CPU gates

From repo root using `..\whack-26\.venv\Scripts\python.exe`:

```powershell
& $py tools\run_cpu_checks.py
& $py -m pytest tools\test_harness_purity.py -q
& $py -c "from harness.quality_ratchet import check_ratchet; r=check_ratchet(); print(r['ok'], r['total'], r['violations'], r['line_violations']); assert r['ok']"
& $py harness\runner\task_lint.py
```

Also run the public false-positive audit (`buildchain/verify_public_validation_false_flags.py`, retain 69/0 or improve) and the audit/probe suites listed in `CODE_QUALITY.md` §3.2 since `test_audit`/design/bench paths change.

### 10.3 Staged rollout to GPU sweeps

1. Land Phase 0 and verify CPU gates/quality ratchet.
2. Land Phase 1 preflight and grounding; validate synthetic shapes and replay saved artifacts read-only (no fixture edits, no target execution feedback into generation).
3. Land Phase 2 isolation/partition/exercised coverage; start advisory where inference is ambiguous, promote hard only after zero false positives on public audit/false-positive suite.
4. Land Phase 3 audit confidence/guard retry/splitting with retry flags initially configurable/off; run a bounded A/B sweep via `gpuq` after CPU pass.
5. Compare strict pass rate, baseline failures, audit-introduced failures, leakage, recovery rounds, retry/split recovery rate, audit wall time, and diagnostic mutation gaps against `full-suite-highvalue-20261231`.

### Acceptance criteria

- Synthetic reproductions of the five baseline-failure classes (direct-call helper contradiction, invented exception bound, malformed parametrize labels, tautology, state branch arithmetic where model/contract evidence exists) are blocked/grounded before baseline/freeze, with row-level diagnostics and static recovery can consume them.
- Hard contract-grounded coverage obligations are no longer downgraded to warnings; explicit untested public callable/clause cannot be reported strict.
- Audit below coverage threshold finishes as `inconclusive` rather than “0 findings, clean”; at most one targeted completion pass.
- Guard retry/splitting never weakens fail-closed authorization; retries are bounded and no-ops/unsafe removals remain rejected.
- Official mutation scoring is unchanged; diagnostics expose hidden gaps tied to baseline-failing tests without changing verdicts.
- All existing CPU gates, purity/generality/hygiene tests, quality ratchet line/exception caps, false-positive audit remain green; held-out fixtures unchanged.

---

## 11. Risks, False-Positive Policy, and What Not to Build

### Main risks and mitigations

- **Over-strict predicate/partition obligations** → start advisory for any inferred/ambiguous template; hard only when derived from explicit public structured text/contract; validate against public false-positive corpus before promotion; fail closed on unmodeled prose.
- **State/capacity arithmetic linter false positives** → do not infer from method names/comments; use pure test-local reference model evaluation or fully parseable explicit contract relations; otherwise advisory/prompt/audit lens only.
- **Recovery failures increase if hard blockers no longer downgrade** → provide precise structured diagnostics + bounded extra coverage round; keep advisory hints soft; test recovery repair paths on synthetic suites; A/B measure pass/strict and cost.
- **Retry/splitting cost or safety regressions** → hard caps (1 retry/test, 3 candidates, 2 guard calls); fresh guard; no retry on safety rejections; split only independent row/assertion/literal ops with authorization; A/B before enabling retry defaults.
- **Runtime coverage leakage/scope** → blind pre-freeze static only; runtime coverage only when implementation available for evaluation/diagnostics; never feed implementation source/lines into generation/audit/guard prompts.
- **Frozen module cap violations** → put logic in new small modules and thin call sites; check `quality_ratchet` continuously.

### Do not build

- Do **not** feed baseline observed actual values, target exception text, implementation frames, or mutation survivors into audit/revision/guard or pre-freeze generation.
- Do **not** change expected values to make baseline pass; baseline is evaluation evidence, not an oracle.
- Do **not** enable `audit_grounding.ground_findings` wholesale fail-closed; prior evidence shows valid findings dropped.
- Do **not** add task/domain-shaped heuristics or keyword tables for specific task classes; use generic structural/mathematical parsing and public contract fields only.
- Do **not** add a generic text-to-state-machine/arithmetic generator by guessing method semantics; restrict state checks to concrete local models/explicit contract relations.
- Do **not** compute an official “potential mutation score” including baseline-failing tests; report diagnostic coverage ties/probes separately.
- Do **not** make every existing coverage warning fatal at once; classify hard vs advisory explicitly and keep metadata hints soft.
- Do **not** add unbounded retries or broad semantic audit by default; deterministic preflight/lenses carry the always-on load, LLM audit stays selective.

---

## 11b. Implementation Status (executed)

This plan was executed incrementally via parallel subagents with disjoint file ownership, followed by parent integration and the full CPU gate. Latest verification:

- `tools/run_cpu_checks.py --with-invariants`: **1339 passed**
- `quality_ratchet.check_ratchet()`: **ok, no violations**
- `tools/test_harness_generality.py`, `test_oracle_free_hygiene.py`, `test_harness_purity.py`: green
- `harness/runner/task_lint.py`: green
- Held-out fixtures untouched; no GPU work used for implementation/testing

Completed:

- **Phase 0 — Integrity/enforcement:** `gate_policy.py`; hard-vs-soft coverage classification and recovery fallback; post-audit postcheck only reverts new hard blockers and records residual soft coverage debt; raw parametrize schema validation/safe label-row unwrapping (`parametrize_schema.py`); guard raw-schema precheck; BoolOp/tautology lint (`assertion_lint.py`); `raises_literal_matrix` selective trigger.
- **Phase 1 — Deterministic preflight:** `preflight_oracle.py` (direct-call/parametrized-row helper oracle), `public_predicates.py` + `validation_grounding.py` + `predicate_scope.py` (typed public predicates, exception-row grounding, scoped multi-parameter clauses), `test_preflight.py` composite integration in `public_validator.py`, recovery diagnostics.
- **Phase 2 — Isolation/partitions/exercised coverage:** `test_observations.py`, `negative_isolation.py`, `partition_templates.py` + `partition_checks.py`, `exercised_coverage.py` + `exercised_raises.py`; integration through `public_validator.py`, `case_obligations.py`, `case_coverage.py`, `test_sizing.py`; false-positive fixes for multi-parameter predicate scope and lambda/helper exception-capture.
- **Phase 3 — Audit/guard loop improvements:** `audit_coverage.py` assertion-site reconciliation/confidence and `audit_status` wiring in `test_audit.py`; additive structured rejection metadata/rejection codes; guard row condition pruning/helper binding; `baseline_triage.py` sanitized triage module wired into `design_heldout_bench.run_case` so every evaluated case records `baseline_triage` (and `execution.baseline_triage`) regardless of audit selection; report-only (no auto-repair).
- **Phase 4 — Diagnostic mutation visibility:** `mutation_diagnostics.py` and env-gated (`INVARIANT_MUTATION_DIAGNOSTICS`, default off) integration in `harness/invariant/execution.py`; official scoring unchanged; optional deep probe helper off by default.

Not yet wired (follow-up options, all safe standalone APIs exist):

- Add one-round deterministic/public-evidence baseline repair on top of the now-wired report-only `baseline_triage` (after A/B validation; no expected-value fitting).
- Merge optional runtime executed-line coverage into `exercised_coverage` in evaluation pipelines (currently static freezes gate + runtime merge helper exists; baseline-failing diagnostics only).
- Enable bounded guard rejection retry in benchmark config after A/B; implement finding-scoped minimal subpatch splitter (`guard_subpatch.py`) as a separate safety-tested change.
- Optional targeted audit completion pass remains env-gated via existing speedup flags; `audit_status` already marks below-gate audits inconclusive.
- Register summary metrics for audit/triage/mutation diagnostics in benchmark aggregation if desired.

## 12. Recommended Immediate Next Moves

If work starts now, do it in this order:

1. **Fix gate severity and post-audit revert semantics** (Phase 0.1) — highest leverage; unlocks existing checkers and stops valid guard patches being discarded.
2. **Raw parametrize schema checks/repair + BoolOp tautology + selective negative-table trigger** (Phase 0.2-0.4) — small deterministic wins.
3. **Direct-call/row pure-helper oracle + exception-row grounding + preflight orchestrator** (Phase 1) — closes the five baseline-failure/root-oracle classes.
4. **Exercised export/clause coverage + negative isolation + scoped partition templates** (Phase 2) — converts remaining non-strict gaps into hard, actionable obligations once false-positive controlled.
5. **Assertion-site audit confidence + guard condition/helper fixes + structured rejection retry/minimal subpatch extraction** (Phase 3) — improves repair efficiency without weakening guard.
6. **Sanitized baseline triage and diagnostic mutation visibility** (Phase 3.6/4) — report hidden gaps and safely repair local structural defects without fitting tests to implementation.
