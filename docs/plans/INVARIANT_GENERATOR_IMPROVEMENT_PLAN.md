# Invariant Test Generator Improvement Plan

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and
> `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore
> runs. This page is a subsystem/research/evidence note, not the canonical
> onboarding or operating rules.

Date: 2026-12-28
Scope: invariant-test generation in blind held-out evaluation, plus the shared
prompt/reporting helpers that support it.

Status: **implemented and validated 2026-12-28 (CPU gates, offline replay, live feature-combination A/B, live blind static-recovery check)**.

## Objective

Improve blind invariant-test generation without weakening the test-blind
boundary:

- keep held-out source, visible probes, gold tests, mutants, baseline/failure
  tails, and evaluation results out of model prompts and pre-freeze retries;
- give the generator only public specification, requirements, planner contract,
  and planner invariants;
- fail closed on malformed or contract-violating generated tests instead of
  silently repairing/dropping them;
- preserve CLI/env/result schemas, compatibility facades, and legacy
  `test_aware` behavior.

Observed motivation from the full blind H1-H24 report
(`buildchain/design_heldout_runs/live-full-h1-h24-blind.json`):

- 19/24 cases reached invariant generation;
- 322 generated tests across those cases, averaging 16.9 per case;
- only 5/19 suites passed the untouched reference baseline in full;
- 34/322 tests failed baseline (~10.6%);
- mutation score was 1.0 on 14/19 cases and mean 0.977, but mutation score was
  computed from baseline-passing tests only, while the suite-wide baseline gate
  failed in 14/19 cases.

The highest-leverage fixes are prompt scoping, deterministic contract rendering,
statement obligation grounding, an obligation-driven sizing/dedup/consolidation
gate, a spec-only pre-freeze conformance gate, and honest reporting. Test sizing
is complexity-driven; no fixed per-invariant test count is used.

## In scope

1. **Fix 1:** align the blind prompt with public evidence and remove
   source-only instructions.
2. **Fix 2:** add a deterministic contract-derived API card for blind prompts.
3. **Fix 4:** wire statement-only obligation cards into blind prompts.
4. **Fix 5:** obligation-driven test sizing, AST deduplication, and enforced
   parameterized/looped consolidation (no fixed per-invariant cap).
5. **Fix 3:** add a spec-only pre-freeze contract-conformance gate with
   fail-closed handling.
6. **Fix 6:** separate baseline cleanliness, mutation strength, and conformance
   diagnostics in reports.
7. **Fix 7:** regression tests for all of the above.

## Out of scope

- **No fixed per-invariant test cap and no silent truncation.** Complexity
  differs greatly across invariants and two tests are often not exhaustive;
  Fix 5 uses obligation coverage, duplicate-intent rejection, and
  parameterized/looped consolidation instead of a hard count.
- Do not change held-out fixtures, public specs, answer oracles, gold tests,
  mutants, or the blind/test-aware scoring criteria.
- Do not add fixture names, scenario IDs, or domain symbols to core prompts,
  helpers, or tests.
- Do not add oracle feedback, baseline-tail repair, salvage, or mutation
  feedback to blind generation.
- Do not change legacy `test_aware`/production generation behavior by default;
  new blind behavior is opt-in through the existing blind evaluation path and
  feature switches.

## Implementation order

1. Fix 1: prompt/source-mode split.
2. Fix 2: contract API card helper and prompt integration.
3. Fix 4: statement obligation card integration.
4. Fix 5: obligation IDs, deduplication, structure gate, sizing stats.
5. Fix 3: conformance gate and pre-freeze integration.
6. Fix 6: report and summary fields.
7. Fix 7: regression tests written alongside each phase and run as final gates.

Fixes 1, 2, and 4 all touch the blind prompt and were implemented together
behind an explicit blind prompt mode. Fix 5 consumes the statement obligation
IDs from Fix 4 and the normalized contract/test entries. Fix 3 consumes the
normalized contract and generated tests. Fix 6 exposes diagnostics from fixes 3,
5, and the existing validator. Fix 7 is developed with each phase, not deferred
to the end.

### Feature switches for A/B testing

Resolved by `design_heldout_bench.invariant_features()` from
`DESIGN_HELDOUT_INVARIANT_FEATURES` or live-runner `--features`:

- unset/empty/`all` -> all five features on;
- `none`/`baseline`/`off` -> all off;
- comma/space-separated names enable only the listed features:
  `prompt`, `card`, `obligations`, `conformance`, `sizing`
  (aliases `fix1`..`fix5`).
- resolved flags are recorded on each case report as `invariant_features`;
  additions to result/summary schemas remain backward-compatible.

---

## Fix 1: align the blind prompt with public evidence

### Files

- `harness/invariant/prompts.py`
- `buildchain/design_heldout_bench.py`
- related prompt tests under `tools/test_invariant*.py` and
  `tools/test_design_heldout_bench.py`

### Changes

1. Split the current `GENERATOR_SYS` rules into a shared base plus mode-specific
   rules:
   - **sourced mode** keeps the existing prompt behavior for production and
     legacy `test_aware` generation;
   - **blind mode** uses only the public contract, invariant statement, target,
     and covers.
2. Add an explicit prompt mode parameter or dedicated helper (for example
   `prompt_mode="sourced" | "blind"` on `build_generation_prompt`, or a
   `build_blind_generation_prompt` wrapper) so existing call sites remain
   source-compatible by default.
3. In blind mode:
   - state that exact module, class, function, method, parameter, keyword-only,
     default, exception, constant, protocol, and field names must come from the
     supplied public contract and invariant/target/covers;
   - scope coverage to the symbols and behaviors required by the invariant and
     contract, not “every public callable in the source”;
   - require a negative/rejection test only when the contract or invariant
     explicitly declares failure behavior;
   - prohibit assertions on unstated return values, validation rules, private
     or underscore attributes, extra helpers, incidental ordering, purity,
     copy/alias behavior, or arbitrary exception classes;
   - require every assertion to be traceable to an explicit invariant clause or
     contract field;
   - remove references to absent `SOURCE` and source-derived `API card`.
4. Resolve the prompt-count contradiction without imposing a cap:
   - treat `tests_per_invariant` as the requested baseline coverage target;
   - explicitly allow additional test functions when needed to cover distinct
     stated clauses or edge classes;
   - prefer consolidating repetitive matrices into one test function with loops
     or `pytest.mark.parametrize` instead of many near-identical functions;
   - do not say “at most N” or hard-code a maximum.
5. Keep `build_invariant_prompt_fn` as the blind benchmark prompt entry point,
   but route it through the new blind prompt builder and public blocks from
   fixes 2 and 4.

### Acceptance

- Sourced-mode prompt tests remain unchanged and pass.
- Blind prompt does not mention missing `SOURCE` or source-derived API card.
- A blind invariant with no failure clause does not demand a negative test.
- Prompt allows more tests when clauses require them and does not impose a hard
  cap.
- Prompt contains only public spec/contract/invariant material and no fixture
  or gold leakage.

---

## Fix 2: deterministic contract-derived API card

### Why

The existing `harness/invariant/prompts.py::api_card` is AST-derived from target
source files. Blind mode has an empty workspace and no target source, so that
helper cannot be used there; using source would also violate the evaluation
boundary. Raw normalized contract JSON is complete but machine-oriented and can
be ambiguous to the model about parameter kinds, defaults, signature spellings,
exceptions, constants, and protocol surfaces. A deterministic rendering of the
public contract gives the model an exact, readable API reference without any
oracle.

### Files

- new `harness/invariant/support/contract_card.py` (or an equivalently small
  focused module under `harness/invariant/`)
- `buildchain/design_heldout_bench.py`
- `harness/invariant/prompts.py` if a small composition hook is needed

### Design

Add a pure helper:

```python
def render_contract_api_card(contract: object, invariant: dict) -> str:
    """Render only public normalized contract metadata for blind prompts."""
```

Input must be the already-normalized public contract from
`design_contract.normalize_contract`; no workspace, filesystem, AST-from-source,
gold data, or held-out fixture objects are accepted.

The rendered card should:

- group exports by `module`;
- show exact `symbol`, `kind`, `signature`, parameter names/kinds/defaults and
  keyword-only markers when present;
- show declared `raises` entries and exception names;
- show constants with values/kinds;
- show class/protocol methods, attributes, bases, and relevant metadata where
  declared;
- show declared `returns` and `behavior` clauses;
- mark exports relevant to the invariant's `target`/`covers` while still
  rendering the rest of the public contract for completeness.

Example shape:

```text
BINDING API CONTRACT (public contract only)
module queuepkg.window:
  class RecentWindow(capacity)
    capacity: required positional parameter
    items() -> list
    push(item) -> None
  raises: ValueError when capacity is invalid
```

Prompt integration:

- `build_invariant_prompt_fn(contract)` passes the normalized contract to the
  card helper and inserts the rendered card as a binding prompt block.
- Keep the normalized contract JSON as supporting detail when useful, clearly
  labeled as public contract data; do not include source or API-card language
  from sourced mode.
- Keep the existing AST `api_card` and sourced prompt behavior unchanged for
  legacy/test-aware generation.

### Acceptance

- Identical normalized contract + invariant produces identical card text.
- Card includes exact signatures, defaults/keyword-only markers, raises,
  constants, protocol/class metadata, and returns/behavior where declared.
- Card generates from contract/invariant alone; changing or clearing a target
  workspace has no effect.
- No source code, gold tests, visible probes, mutant names, or fixture-specific
  vocabulary appear in the card.
- Legacy sourced `api_card` tests remain green.

---

## Fix 4: wire statement-only obligation cards into blind prompts

### Why

`harness/invariant/support/invariant_contract.py` already provides
`split_clauses`, `statement_obligations`, and `statement_obligation_card`:
deterministic clause extraction plus generic edge-class hints derived only from
the invariant statement. It is oracle-free and currently not used by the
blind benchmark prompt (`build_invariant_prompt_fn` calls
`build_generation_prompt` directly). Wiring it in provides a per-invariant
clause checklist without introducing hidden data.

The hints are generic regex heuristics and can over-trigger or miss phrasing;
they must remain advisory “applicable clause” guidance, never new mandatory
behavior or a source-derived requirement.

### Files

- `harness/invariant/support/invariant_contract.py`
- `buildchain/design_heldout_bench.py`
- `harness/invariant/prompts.py` (composition hook from fix 1)

### Changes

1. Reuse `split_clauses()` and `statement_obligations()` directly in the blind
   prompt path. Do **not** call `build_statement_obligation_prompt()` from the
   blind prompt if it pulls in sourced/synthetic language or imports the
   `invariant_tests` compatibility facade at module import time.
2. Decouple the obligation helper from the legacy facade:
   - keep the compatibility function/behavior for legacy callers;
   - import the prompt builder lazily or directly from
     `harness.invariant.prompts` inside the legacy wrapper only;
   - keep `statement_obligations` and `statement_obligation_card` pure
     functions usable by the benchmark without facade import cycles.
3. Insert `statement_obligation_card(statement_obligations(inv))` into the
   blind user prompt after the contract/invariant block.
4. Preserve the card's guardrails:
   - cover every applicable stated clause with concrete assertions;
   - do not add tests for synthetic-only/private helpers or behavior not stated
     in the invariant/contract;
   - treat hints as applicable edge-class reminders, not as permission to
     invent validation or return contracts.
5. Add no new source, oracle, synthetic implementation, or fixture data to this
   prompt.

### Acceptance

- Blind prompt includes the clause/obligation card for each invariant.
- The card is derived only from the invariant statement; it changes when the
  statement changes and does not inspect workspace source.
- Statement-only card tests and existing `test_invariant_contract.py` remain
  green.
- No synthetic-source caveat or helper names are pulled into the blind card.

---

## Fix 3: spec-only pre-freeze contract-conformance gate

### Files

- new `harness/invariant/support/contract_conformance.py`
- shared predicates reused from `harness/design/contract_eval.py`
- integration in `buildchain/design_heldout_bench.py`
- optional test/helper exports as needed under `harness/invariant/`

### Design

Add a pure validator:

```python
def check_test_conformance(
    tests: list[dict],
    contract: object,
    invariants: list[dict],
) -> dict:
    """Check generated tests against public contract/invariant facts only."""
```

Return structured diagnostics:

```json
{
  "ok": true,
  "blocking": [{"test": "test_name", "rule": "...", "message": "..."}],
  "warnings": [],
  "checked_tests": 3
}
```

Use only normalized public contract and invariants. Do not accept a workspace,
source path, gold object, baseline output, or mutant list.

Contract index to derive:

- modules and exported symbols, symbol kinds;
- signatures and parameter names/kinds/defaults/keyword-only markers via
  `contract_eval.signature_info`, plus `keyword_only`/`defaults` metadata when
  present;
- declared exception names and conditions via
  `contract_eval.parse_raises_list` / `declared_raises_names`;
- constants and values/kinds;
- protocol/class methods, attributes, and bases where declared;
- declared `returns` and behavior text.

AST checks, kept conservative:

1. Imports:
   - allow stdlib, `pytest`, and contract modules/symbols;
   - reject placeholder modules, undeclared modules, and undeclared imported
     symbols;
   - ignore locally defined classes/functions/helpers in the generated test
     module.
2. Attribute/symbol access:
   - reject private/underscore public API access on imported contract objects
     (unless explicitly part of the public contract, which should normally not
     happen);
   - reject references to module-level symbols absent from the contract.
3. Direct calls:
   - for calls to imported contract functions or class constructors, compare
     keyword names and required/positional shape against the declared signature
     where statically knowable;
   - optionally track simple local bindings (`obj = Class(...)`) for instance
     method calls; start stricter checks as warnings if inference is uncertain.
4. Exceptions:
   - collect explicit `pytest.raises(...)`/`try` handler exception types used
     as expected failure assertions;
   - reject unstated exception assertions when neither contract nor invariant
     statement/oracle declares that failure behavior;
   - reject wrong exception classes relative to declared names.
5. Return assertions:
   - conservatively flag direct assertions on call results where neither the
     contract `returns` nor invariant text says a return value is specified, for
     example `assert fn(...) == ...`, `assert fn(...) is None`, or
     `isinstance(fn(...), ...)`;
   - avoid flagging assertions on documented state/accessors or result values
     assigned from calls whose contract explicitly declares returns.

False-positive guardrails:

- Start with a narrow blocking rule set and put uncertain static analysis in
  `warnings`; only promote rules with paired positive/negative controls.
- Always run the 24-case blind CPU selftest and gold/reference controls before
  making a rule blocking.

### Integration and fail-closed policy

In `buildchain/design_heldout_bench.py::run_case`, in the blind authoring phase:

1. After parsing/normalizing each invariant's generated tests and existing
   `ast_problems` checks, call `check_test_conformance(tests, contract,
   norm_invs)` before adding tests to `combined_tests` or freezing them.
2. Store full conformance diagnostics in
   `generated_tests["per_invariant"]` (counts, blocking issues, warnings,
   accepted/rejected test names).
3. On any blocking issue:
   - do **not** freeze or baseline/mutation-evaluate the invalid suite;
   - do **not** send baseline or mutation feedback to the model;
   - record `conformance_ok=False` and `rejected_tests` for diagnostics;
   - end that case with an explicit generation/conformance failure outcome
     (for example `invariant_conformance_failed`) and keep `pass=False`;
   - preserve already-generated artifacts for inspection only.
4. Preserve `test_aware` behavior unless the gate is explicitly enabled in a
   later opt-in change.

### Acceptance

- Contract-violating generated tests are rejected before baseline/mutation
  execution and never enter `combined_tests`.
- Valid contract-conformant tests, including loops/parametrized checks,
  declared exceptions, local helpers, and documented returns, pass.
- Failure is recorded with exact test name/rule/message; no silent repair or
  salvage.
- Blind one-shot call count/no-feedback invariants remain intact.

---

## Fix 6: reporting separates baseline cleanliness, mutation strength, and conformance

### Files

- `harness/invariant/execution.py` (`validate_one` test entries and summaries
  if appropriate)
- `buildchain/design_heldout_bench.py` (`run_case`, `summarize_report`)
- tests under `tools/test_invariant_tests.py` and
  `tools/test_design_heldout_bench.py`
- docs/result schema notes

### Changes

Preserve existing keys and add fields instead of renaming/removing them.

1. Per-test baseline result:
   - keep `baseline_ok`;
   - add `baseline_failure_kind` with a small deterministic taxonomy:
     `guard`, `import`, `assertion`, `exception`, `timeout`, `flaky`, `other`.
   - classify from existing guard/result/tail state; do not expose baseline
     tails to prompts.
2. Per-case execution report:
   - keep existing `baseline_ok`;
   - add `suite_baseline_pass` as an explicit alias;
   - add `baseline_tests: {total, passed, failed, pass_ratio}`;
   - add `baseline_failing_tests: [{name, failure_kind}]`;
   - add `mutation_score_basis: "baseline_passing_tests_only"`;
   - add `mutation_scored_test_count` (or `baseline_good_tests`);
   - where conformance applies, add `conformance_ok` and rejected-test counts.
3. Per-invariant `generated_tests` entry:
   - preserve `n_tests`, `error`, `repairs`, `salvaged_tests`, `guards`,
     `baseline_ok`;
   - add `n_requested`/`n_parsed` (or equivalent count names),
     `n_accepted`, `n_rejected`;
   - add `conformance_ok`, `conformance_blocking_count`,
     `conformance_warning_count`, and rejected test names on failure.
4. `summarize_report(cases)`:
   - preserve all existing summary keys and their semantics;
   - add `generated_cases`, `conformance_failed_cases`;
   - add `baseline_passing_tests`, `baseline_failing_tests`,
     `baseline_test_pass_ratio`;
   - add `baseline_failure_kinds` histogram;
   - add `mutation_score_basis`;
   - add `mean_mutation_score_baseline_clean_cases` computed only over cases
     whose full suite passed baseline;
   - keep `mean_mutation_score` for backward compatibility while documenting
     its existing baseline-good-tests-only basis.
5. Update CLI/report documentation so readers do not interpret mutation score
   alone as suite readiness.

### Acceptance

- A report with passing and failing baseline tests shows exact counts, ratio,
  failure kinds, and mutation-scope metadata.
- Existing report/summary keys remain present with the same types.
- Baseline-failing tests are distinguishable from mutation misses in both case
  and summary output.
- Conformance failures and rejected counts appear explicitly.

---

## Fix 7: regression controls and verification

### New/updated tests

1. **`tools/test_invariant_blind_prompt.py`** (new)
   - blind prompt contains no `SOURCE`/source-derived `API card` instructions;
   - invariant with no failure clause does not require a negative test;
   - prompt allows more test functions when distinct clauses require them, with
     no fixed cap;
   - sourced-mode prompt retains existing behavior.
2. **`tools/test_invariant_contract_card.py`** (new)
   - deterministic card rendering;
   - exact module/symbol/signature/parameter/default/keyword-only/raises/
     constants/protocol/behavior content;
   - workspace/source independence;
   - no fixture/gold leakage.
3. **`tools/test_invariant_contract.py`** (extend)
   - blind prompt includes statement obligation card;
   - obligation card is derived only from invariant statement;
   - no synthetic-only helper requirements or facade import regressions.
4. **`tools/test_invariant_contract_conformance.py`** (new)
   - rejects undeclared module/symbol, placeholder module, private attribute,
     wrong keyword/arity, undeclared/wrong exception, and unstated direct return
     assertion;
   - accepts valid declared contract usage, declared exceptions, local helpers,
     loops/parametrized checks, and documented return assertions;
   - verifies pure/no-workspace behavior.
5. **`tools/test_blind_evaluation.py`** (extend)
   - fake model returns contract-violating test: conformance rejects before
     freeze, no baseline/mutation feedback, one chat call, no salvage/repair;
   - conformance diagnostics and failure outcome are recorded;
   - conformant blind selftest remains green;
   - existing visible/gold leakage controls stay intact.
6. **`tools/test_design_heldout_bench.py`** (extend)
   - report/summary baseline counts, pass ratio, failure kinds, mutation score
     basis, conformance fields;
   - backward-compatibility checks for existing keys;
   - 24/24 blind CPU selftest remains strict 1.0.
7. **`tools/test_invariant_tests.py`** (extend if `validate_one`/summary output
   changes)
   - validate new test-entry/summary fields without weakening existing
     assertions.

### Final verification

```powershell
$py = '..\whack-26\.venv\Scripts\python.exe'
& $py -m pytest tools\test_invariant*.py -q
& $py -m pytest tools\test_blind_evaluation.py tools\test_design_heldout_bench.py -q
& $py tools\run_cpu_checks.py --with-invariants
& $py -m pytest tools\test_harness_purity.py tools\test_oracle_free_hygiene.py -q
& $py -c "from harness.quality_ratchet import check_ratchet; r=check_ratchet(); print(r['ok'], r['total'], r['violations'], r['line_violations']); assert r['ok']"
& $py harness\runner\task_lint.py
```

Also run the blind 24-case CPU selftest and confirm `24/24 strict 1.0` with no
conformance false positives. Optional live validation may be run only through
`gpuq` after CPU gates pass, with no task-set edits during a sweep.

### Documentation

Update the affected subsystem notes/status (for example
`docs/plans/BLIND_EVALUATION_IMPLEMENTATION_PLAN.md` and the invariant section
of `docs/plans/HARNESS_REFACTOR_PLAN.md`, or this plan's status footer) with implementation
evidence and commands. Append any recurring mistake to `docs/HARNESS_MISTAKES.md`.

## Fix 5: obligation-driven sizing, deduplication, and parameterized consolidation

This follow-up is implemented. It preserves flexible suite sizing while
forbidding redundant literal-variation functions.

### Core sizing rule

Replace a per-invariant count cap with an obligation-based sizing rule:

1. Derive deterministic **test intents** from public inputs only:
   - invariant clauses from `split_clauses()` / `statement_obligations()`;
   - contract signatures, defaults/keyword-only parameters, exceptions,
     constants, protocols, return/state behavior;
   - stable obligation IDs such as `I1:clause:3`,
     `I1:hint:boundary`, `I1:raise:ValueError`.
2. Define a test intent as roughly `(target symbol, invariant clause or
   obligation, behavior class, setup/observation mode)`.
3. Accept a suite when every applicable intent has at least one test case.
4. Allow additional test functions only when they cover:
   - a new intent/obligation;
   - a distinct behavior class (success path vs declared exception path vs
     multi-step state sequence vs interaction/injection); or
   - an incompatible setup or observation mode that cannot share one fixture.
5. Treat `tests_per_invariant` as a baseline target or floor, never a ceiling.
   Low-complexity invariants naturally produce 1-2 functions; high-complexity
   stateful invariants may produce as many functions as needed. Repetitive
   inputs belong in parameter rows inside one function, not separate functions.
6. The budget is therefore **semantic coverage, not function count**: complex
   invariants are not blocked for needing several functions, while simple
   invariants with many near-identical tests fail because they duplicate
   intents without adding obligations.

Optionally compute a public **complexity profile** for prompt guidance and
reporting, without using it as a hard rejection threshold:

```json
{
  "clauses": 5,
  "distinct_symbols": 2,
  "declared_exceptions": 1,
  "boundary_classes": 3,
  "stateful_transition_groups": 2,
  "estimated_intents": 8
}
```

### Parameterized/looped consolidation enforcement

Enforce consolidation through the prompt, structured metadata, and an AST gate.

**Prompt rules:**

- When several inputs exercise the same target, invariant clause, and assertion
  path, emit one test function using `@pytest.mark.parametrize` or a loop over
  case tuples.
- Create separate functions only for distinct clauses/behavior modes or
  incompatible setup.
- Use fresh objects/state per parameter row.
- Keep success and expected-exception paths separate or clearly parameterized.
- Use readable row IDs/messages, and do not emit one function per literal value.

**Structured test metadata** for blind generated tests:

```json
{
  "name": "test_rejects_invalid_limits",
  "kind": "negative",
  "intent": "I1:raise:limit",
  "covers": ["I1:clause:2", "I1:hint:boundary"],
  "group": "validation:limit",
  "code": "..."
}
```

`sourced`/`test_aware` generation may ignore these fields; blind generation
requires them and validates their shape while preserving compatibility.

**AST structure gate** (`test_structure_problems()` alongside
`ast_problems()`):

1. Group functions by `(target symbol, intent/covers, behavior kind)`.
2. If multiple non-parameterized functions target the same group, require
   consolidation into `pytest.mark.parametrize` or a simple loop over case
   tuples with assertions per row.
3. For parameterized/loop tests, check structurally that:
   - case variables are used in both the call and assertion/expected value;
   - the body is not a vacuous loop or constant assertion;
   - expected exceptions are parameterized using declared exception types;
   - each row creates fresh state rather than mutating shared objects;
   - at least one meaningful assertion exists.
4. Reject multiple functions identical except for constants/literal inputs:
   that indicates they should be one parameterized function.
5. Allow an explicit exception for incompatible setup/observation groups using
   structured metadata rather than model prose.

Fail closed on violations: record the diagnostic and do not freeze the invalid
suite. Do not silently rewrite arbitrary model code into a parameterized test.

### Deduplication at intent + AST level

1. **Exact duplicates:** canonicalize test ASTs (ignoring formatting/docstrings
   and, where safe, assertion message text) and remove exact duplicate
   functions deterministically, merging their `covers`/intent sets. Record the
   removed names explicitly.
2. **Alpha-equivalent duplicates:** normalize local variable names and
   constants to placeholders; if two bodies share a call/assertion template and
   differ only in literals, require them to become one parameterized test.
3. **Intent duplicates:** if two functions test the same
   `(target, obligation, behavior kind)` with equivalent assertions, keep the
   stronger/more complete one or merge rows into a parameterized function and
   report it.
4. **Cross-invariant duplicates:** if two invariants generate the same test for
   the same target/behavior, keep one function and attach it to both invariant
   obligations.
5. **Do not deduplicate** tests with materially different operations, assertion
   semantics, expected exceptions, ordering/copy requirements, or state
   transitions.
6. Report deduplication explicitly (`deduped_tests`, `merged_intents`,
   `kept_tests`) rather than silently shrinking the suite.

### Adaptive examples

- Simple pure function with two clauses: one normal-path parameterized test plus
  one declared-error parameterized test (2 functions).
- Medium invariant with ordering, validation, and copy semantics: 3-5
  functions, some with parameter matrices.
- Stateful class with many transitions: 6-10+ functions can be accepted when
  each has a distinct setup/behavior intent.
- Model emits 10 one-case functions for the same clause: rejected and required
  to consolidate into one parameterized test.
- Two functions are not treated as automatically sufficient for every
  invariant; complexity and distinct intents determine suite size.

### Future validation and reporting

Add per invariant/case fields alongside fix 6 reporting:

- `obligation_count`, `distinct_intent_count`;
- `test_functions`, `parameterized_functions`, `parameter_rows`;
- `deduped_tests`, `merged_parameterized_groups`;
- `uncovered_obligations`, `duplicate_intents`;
- `consolidation_required` and rejection reasons.

Regression controls for the follow-up:

- accept one function with 10 parameter rows;
- reject ten single-value functions for the same intent and require
  parameterization;
- accept separate functions when setup/behavior differs;
- reject loops that do not use the loop variable in the call/assertion;
- remove exact/alpha-equivalent duplicates while preserving merged intents;
- keep 24/24 blind selftests and mutation sensitivity unchanged.

One caveat: parameterization reduces function count, runtime, duplicate runs,
and diagnostic noise; it does **not** by itself reduce the chance that one
speculative row fails baseline. That risk remains addressed by prompt scoping
(fix 1) and the conformance gate (fix 3). Deduplication and parameterization
mainly prevent redundant work and duplicate coverage while allowing
complexity-driven suite size.

## Implementation status and A/B validation (2026-12-28)

### Implemented

- `harness/invariant/prompts.py`: blind prompt mode/rules, metadata-preserving
  `parse_generation` fields (`intent`, `covers`, `group`).
- `harness/invariant/support/contract_card.py`: deterministic public-contract
  API card renderer (fix 2).
- `harness/invariant/support/invariant_contract.py`: stable obligation IDs,
  blind-safe obligation card, facade decoupling (fix 4).
- `harness/invariant/support/test_sizing.py`: obligation coverage/intent checks,
  exact AST dedupe, literal-variant and loop/parametrize consolidation checks
  (fix 5, no fixed cap).
- `harness/invariant/support/static_recovery.py`: bounded test-blind
  static-diagnostic regeneration (`generate_with_static_recovery`,
  `build_static_diagnostics`, `build_recovery_messages`, `should_retry`).
  Uses only public contract/invariant/code diagnostics; no held-out source,
  gold data, baseline tails, mutants, or evaluation results.
- `harness/invariant/support/test_sizing.py`: adds literal `parametrize`
  row-shape/arity validation (`parametrize_row_shape`) before freeze.
- `harness/invariant/support/contract_conformance.py`: spec-only pre-freeze
  import/symbol/signature/private/exception/return conformance checks (fix 3).
- `harness/invariant/execution.py` and `buildchain/design_heldout_bench.py`:
  baseline failure kinds, baseline/mutation-basis/conformance/sizing report and
  summary fields, fail-closed blind gate integration, cross-invariant dedupe,
  `invariant_features` switch/report metadata (fix 6).
- `buildchain/design_heldout_live_run.py`: `--features` /
  `DESIGN_HELDOUT_INVARIANT_FEATURES` plumbing.
- Regression suites: `tools/test_invariant_blind_prompt.py`,
  `test_invariant_contract_card.py`, `test_invariant_contract_conformance.py`,
  `test_invariant_test_sizing.py`, plus extensions to contract, invariant,
  blind-evaluation, heldout-bench and hardening suites (fix 7).

Feature switches (`DESIGN_HELDOUT_INVARIANT_FEATURES` / `--features`): `all`,
`none`, or comma list of `prompt`, `card`, `obligations`, `conformance`,
`sizing` (aliases `fix1`..`fix5`). Resolved flags are recorded per case under
`invariant_features`.

Blind static recovery is separately opt-in via
`DESIGN_HELDOUT_INVARIANT_RECOVERY` / `--invariant-recovery` (`none` default,
`static`) with bounded rounds
(`DESIGN_HELDOUT_STATIC_RECOVERY_ROUNDS`, default 2). Reports record
`invariant_recovery_mode`, `static_recovery_feedback_used`,
`static_recovery_exhausted`, per-invariant `static_recovery` attempt history,
and summary `static_recovery_*` aggregates. `generation_feedback_used` remains
`false` for blind recovery (it means no held-out feedback), and `salvaged_tests`
remains 0.

Blind static recovery flow: initial model generation →
`ast_problems` + enabled sizing/conformance gates (and parametrize row-shape
checks) → on blocking public diagnostics, a bounded conversation turn containing
the original public prompt, prior assistant reply, and compact diagnostics
(never pytest output) → validate again; repeat identical diagnostics stop early;
exhaustion fails closed as `invariant_static_recovery_exhausted` without
baseline/mutation/salvage.

### CPU verification

- Targeted invariant + blind/design/hardening suite: **247 passed**
- `tools/run_cpu_checks.py --with-invariants`: **829 passed**
- `test_harness_purity.py` + `test_oracle_free_hygiene.py`: **6 passed**
- `quality_ratchet.check_ratchet()`: **ok=True, 0 violations, 0 line violations**
- `harness/runner/task_lint.py`: **ok**
- 24-case blind CPU selftest remains **24/24 strict 1.0**

### Offline A/B replay (all prior live blind outputs)

Artifact:
`buildchain/design_heldout_runs/ab-invariant-features-offline.json`
(snapshot `buildchain/design_heldout_runs/live-20261226-105647`, 19 generated
cases, 322 tests, 33 baseline-failing tests in original report). This replays
saved pre-change outputs through conformance and sizing gates only; prompt/card
effects cannot be replayed.

| combination | blocked cases | blocked tests | caught baseline-fail tests | baseline-clean false blocks | deduped |
|---|---:|---:|---:|---:|---:|
| baseline | 0 | 0 | 0 | 0 | 0 |
| conformance | 4 | 4 | 3 | 0 | 0 |
| sizing | 3 | 3 | 3 | 0 | 0 |
| conformance+sizing | 4 | 4 | 3 | 0 | 0 |

Blocked cases were H7, H13, H14, H19; H13's over-specified public-surface test
was blocked by conformance even though its baseline was already failing from
other tests. No baseline-clean case was falsely blocked.

### Live A/B feature combinations (3-case representative subset)

Cases: H1_recent_window, H2_discount_cents, H14_ledger_totals.
Artifacts: `buildchain/design_heldout_runs/ab-live-summary.json`,
`live-ab-full-r3.json`, `ab-live-comparison.json`; GPU job
`job-8461f51a` (4 combos, 54m) plus clean full rerun `job-fad2f4f6` (~23m)
after fixing two conservative sizing false positives found by the first full
pass (mixed parametrized+single same intent; auxiliary unused label column).

| combo | features | pass | planner satisfied | contract/inv rubric OK | baseline-clean cases | baseline test pass | strict mutation cases | gate failures | elapsed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | none | 0/3 | 1/3 | 3/3, 3/3 | 0/3 | 6/8 = .750 | 1/3 | 0 | 540s |
| grounding | prompt,card,obligations | 0/3 | 2/3 | 3/3, 2/3 | 1/3 | 51/57 = .895 | 1/3 | 0 | 1313s |
| no_sizing | +conformance | 1/3 | 2/3 | 2/3, 3/3 | 1/3 | 34/37 = .919 | 2/3 | 0 | 769s |
| full | all (incl. sizing) | 1/3 strict | 3/3 | 1/3, 1/3 | 1/3 | 57/61 = .934 | 3/3 | 0 | 1366s |

Case detail: H1 passed strict at 1.0 mutation/1.0 baseline under `no_sizing`
and `full` (full: 11/11 baseline tests); baseline H1 failed baseline at 6/8
with 2 assertion failures. H2/H14 in `full` reached execution with strict
mutation score 1.0, but failed planner contract/invariant rubrics and held
2/2 baseline test failures each (assertion/import kinds). Planner statuses and
clarification outcomes varied across combos (baseline H2 planner failed, H14
unmatched question; grounding H2 clarification stop; no_sizing H14 unmatched),
so the 3-case live matrix is noisy and should not be over-attributed to any one
generator feature; the all-19 offline gate replay is the cleaner signal that
the new gates catch malformed baseline-failing tests with zero baseline-clean
false blocks. Full also exercised sizing enforcement successfully: 62 test
functions, 46 parameterized functions, 463 parameter rows, 0 sizing/conformance
gate failures in r3.

### Blind static-diagnostic recovery live check (2026-12-28)

Artifact: `buildchain/design_heldout_runs/live-ab-full-recovery.json`
(job `job-02d7a8f1`, same 3 cases, features `all`, `--invariant-recovery
static`).

- Summary: `passed=1/3` (H1 strict pass, zero recovery attempts needed);
  `static_recovery_cases=3`, `static_recovered_cases=0`,
  `static_recovery_exhausted_cases=1`, `static_recovery_extra_attempts=2`.
- **H1:** initial generation passed all static gates and evaluation
  (11/11 baseline, mutation 1.0); no retry.
- **H2:** initial generation passed all static gates (14/16 baseline,
  mutation 1.0), so static recovery was never triggered. Its two assertion
  failures are semantically wrong expected values; no public static signal can
  identify them without executing against a reference/oracle. It still failed
  contract/invariant rubric wording coverage and baseline.
- **H14:** parametrize row-shape validation caught the malformed
  `test_zero_sum_with_multiple_accounts_parametrized` rows **pre-freeze**
  (`parametrize_row_shape`: row 1 declares 2 parameters but supplies 5 values;
  row 2 supplies a non-sequence value). Two static recovery turns were issued.
  The model changed row 1 but still produced invalid shapes (6 values, then
  repeated 6 values), so recovery stopped on the repeated diagnostic and failed
  closed as `invariant_static_recovery_exhausted`; no baseline/mutation/salvage
  ran. Contract/invariant rubric wording failures (totals boundary / alphanumeric
  validation) also remained untouched because they are upstream planner/rubric
  issues, not generator-static diagnostics.

Interpretation of the recovery limits:

1. **Static recovery fixes/identifies only mechanically expressible errors.**
   H14's malformed parametrize structure was detected pre-freeze instead of
   surfacing as a collection/import failure; H2's wrong arithmetic expectations
   produced no static diagnostic and were not recovered.
2. **Detection is stronger than model repair on this small sample.**
   The gate caught the structural defect, but the local model failed to produce
   a valid artifact after two recovery turns (0/1 triggered cases recovered),
   so fail-closed exhaustion is currently doing the safety work.
3. **Recovery cannot repair rubric/planner coverage failures** or semantic
   test expectations without leaking benchmark rubric/oracle information, which
   would violate blind evaluation.
4. **Recovery does not replace conformance/sizing gates or production repair**;
   it reduces malformed-output noise from public evidence only, while semantic
   baseline failures still require test-aware repair or a better specification.

## Risks and guardrails

- **Over-strict conformance:** start with conservative blocking rules; keep
  uncertain checks as warnings until positive/negative controls prove them.
- **False rejection of valid gold/reference tests:** 24-case selftest is a
  required gate before enabling a rule.
- **Prompt bloat/duplication:** keep contract card, contract JSON, and
  obligation card clearly labeled and concise; do not repeat source-derived
  language.
- **Facade/import cycles:** keep support helpers pure and avoid importing legacy
  `invariant_tests` facades at prompt-module import time.
- **Schema compatibility:** add fields, do not rename/remove existing result and
  summary keys.
- **Test-blind boundary:** conformance sees only public contract/invariant/tests;
  no baseline tails or gold objects enter prompts or retries.
- **Generic harness:** no fixture symbols, package names, case IDs, or scenario
  vocabulary in implementation, prompts, or tests.
- **No fixed test cap:** do not add truncation or maximum-per-invariant logic in
  the immediate work; the follow-up Fix 5 design above uses obligation-driven
  sizing, deduplication, and parameterized consolidation instead.
