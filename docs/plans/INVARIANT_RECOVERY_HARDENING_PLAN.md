# Invariant Static Detection, Recovery Hardening, and Grading Prevention Plan

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md`
> and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for
> task/kernel/restore runs. This page is a subsystem/research plan, not the
> canonical onboarding or operating rules.

Date: 2026-12-28
Scope: expand public-only static detection, improve bounded test-blind static
recovery, fix semantic rubric false negatives, add diagnostic-only evaluation
controls, and harden prevention of runtime/environment failures.

Status: **implemented and validated 2026-12-28 (CPU/fake controls, saved-output rubric re-score, frozen public-rule metadata, and expanded live GPU A/B)**.

## Evidence and starting point

Implemented already (see `docs/plans/INVARIANT_GENERATOR_IMPROVEMENT_PLAN.md`):

- source-blind prompt / contract API card / statement obligation card;
- obligation-driven sizing and deduplication;
- spec-only conformance gate;
- bounded blind static recovery
  (`--invariant-recovery static` / `DESIGN_HELDOUT_INVARIANT_RECOVERY=static`);
- `parametrize` row-shape validation;
- baseline/conformance/sizing reporting fields.

Latest live static-recovery check (`live-ab-full-recovery.json`,
`job-02d7a8f1`, H1/H2/H14 with `--features all --invariant-recovery static`):

- H1: strict pass, no recovery needed.
- H2: no static diagnostics triggered; 2/16 baseline assertion failures from
  wrong expected arithmetic values; contract/invariant rubric wording failures.
- H14: malformed `parametrize` rows were caught pre-freeze
  (`parametrize_row_shape`); two recovery turns changed 5 values to 6 values and
  repeated invalid row shape; recovery exhausted fail-closed.
- Summary: `static_recovered_cases=0`, `static_recovery_exhausted_cases=1`,
  `static_recovery_extra_attempts=2`, still 1/3 strict passes.

Inspecting the actual H2/H14 recovery contract and invariant text shows the
rubric failures are mostly lexical/semantic false negatives in grading:

- H2 contract says “when minimum is omitted it is 0”; invariant says
  `minimum=0`; grader wanted literal `default`/`defaults`.
- H14 invariant says “sum to zero is still present as a key”; contract says
  include accounts whose summed amounts total zero; grader wanted specific
  zero-total/present phrase combinations.
- H14 invariant says characters in `'A'..'Z'` or `'0'..'9'`; grader wanted
  `alphanumeric`/`a-z`/`0-9` wording.

The H2 wrong expected values and H14 malformed parametrize table are genuine
generated-test defects, not reference-implementation defects. The rubric
failures are benchmark evaluator/grading defects, not product or test-runtime
defects.

## Goals

1. Expand public-only static detection to catch more mechanical, structural,
   contract, protocol, contradiction, and pytest-collection errors before
   freeze.
2. Improve static recovery so models have enough public diagnostic detail,
   structure, and response modes to fix malformed artifacts reliably.
3. Replace wording-sensitive rubric false negatives with generic semantic
   equivalence checks, without fixture-specific phrase hunks.
4. Add an opt-in diagnostic-only evaluation mode for exhausted recovery so
   researchers can inspect final artifacts without counting them as passes or
   feeding results back.
5. Prevent runtime/environment/flakiness failures through static rules,
   isolation, deterministic test design, and accurate failure taxonomy.
6. Preserve the test-blind boundary, existing CLI/env/result schemas,
   compatibility facades, and legacy `test_aware` behavior.

## Non-goals and guardrails

- Never feed held-out source, gold tests, visible probes, mutants, baseline
  pytest tails, coverage/mutation outputs, or held-out rubric clauses into
  generator prompts or recovery turns.
- Keep `evaluation_mode=blind`; static recovery is public-evidence-only.
  Diagnostic-only evaluation must never set `pass`, `strict_pass`, or salvage
  counters and must never feed results back to the model.
- No fixed per-invariant test cap and no silent truncation/salvage.
- No task IDs, fixture symbols, package names, or scenario phrases in core
  harness code or prompts.
- No fixture edits while a queued/running sweep can observe them; freeze
  manifest updates require a deliberate versioned change.
- New code under `harness/invariant/support/` or `harness/design/` with module
  size and broad-exception ratchet compliance; legacy facades preserved.
- Every static check must have paired valid/invalid generic controls and pass
  gold/reference false-positive controls before becoming blocking.

---

## Phase 1: Expand public static detection

### 1.1 Pytest collection and schema validation

Add `harness/invariant/support/pytest_static.py` with
`pytest_static_problems(tests: list[dict]) -> list[dict]` (or equivalent pure
helper) and call it from the blind static validator before freeze.

Checks:

- duplicate test/function names within a module/suite;
- malformed decorators, `pytest.mark.parametrize` argument structure, duplicate
  parameter names, invalid/ambiguous `ids`, malformed `pytest.param(...)` calls;
- literal parametrize row expansion: exact parameter-count match, tuple/list
  rows for multi-param tests, sequence rows for `pytest.param`, no non-sequence
  rows where tuples are required (extends current `parametrize_row_shape`);
- fixture-like function parameters must be supplied by parametrize or be known
  pytest fixtures (`tmp_path`, `monkeypatch`, `capsys`, etc.);
- tests with no assertions/expected failure checks (reuse existing guard
  semantics);
- malformed helper signatures/calls where statically resolvable;
- obvious `pytest.raises`/`pytest.warns` shape errors.

Report issue records with `{test, rule, message, line?, excerpt?}` where
`excerpt` is a bounded line from the generated public test code (never hidden
files).

Acceptance:

- H14-style malformed row table is rejected pre-freeze with exact line/row
  details.
- Valid parametrize, `pytest.param(..., id=...)`, fixtures, single-param scalar
  rows, and looped tables remain accepted.
- Gold/reference fixture tests remain accepted (in modes that run gates).

### 1.2 Protocol/fake validation and injected-dependency checks

Extend `harness/invariant/support/contract_conformance.py`:

- index `protocol` exports and their declared methods/attributes/signatures;
- detect local fake classes/objects passed as injected parameters or bound to
  dependency names mentioned by contract parameter/testability metadata;
- validate fake classes provide required methods with compatible signatures;
- reject calls/patches on fake attributes not declared by the protocol where
  unambiguous; keep uncertain inference as warnings;
- flag network/real-clock/real-sleep use when contract requires injected
  fakes/callables.

This is generic: derive method names and signatures from the public contract,
not fixture names.

Acceptance:

- A fake client missing a required protocol method is rejected or warned
  according to the conservative rule set.
- A complete local fake and plain callable injection remain accepted.

### 1.3 Static contradiction and assertion-evidence checks

Add `harness/invariant/support/test_quality.py`:

- collect statically evaluable call literals and expected outputs from simple
  `assert call(args) == expected` and parametrize rows;
- flag direct contradictions where the same public target + literal arguments
  have two different expected values across tests (blocking);
- verify each test's declared `covers`/intent maps to at least one non-vacuous
  assertion involving the target or documented state/exception behavior;
- flag tests that only assert `isinstance`, truthiness, `is not None`, or
  duplicated constants when a concrete value/order/exception is required
  (initially warnings unless controlled);
- flag unused/misleading metadata and claimed obligation coverage with no
  corresponding assertion evidence;
- detect obvious missing declared failure paths only where the contract states
  them explicitly (warning first, then blocking after controls).

Do not attempt general semantic theorem proving in Phase 1; contradictions and
evidence checks should be narrow and exact.

### 1.4 Public-contract executable rule/examples support (optional high leverage)

To catch H2-style wrong expected formula values without held-out execution,
allow the **public contract** to carry optional structured rule metadata:

```json
{
  "symbol": "discount_cents",
  "rules": {
    "formula": "max(minimum, cents - (cents * percent // 100))",
    "examples": [{"args": [100, 10], "kwargs": {"minimum": 0}, "expected": 90}]
  }
}
```

Implement a pure safe-expression evaluator only for a tiny allow-listed
arithmetic/comparison grammar (no arbitrary eval/exec), or evaluate explicit
`examples` only. Generated test literals/asserts can then be checked against
public rules/examples statically. If no rule/examples are present, behave as
today.

This requires contract schema/prompt guidance and a deliberate frozen fixture
version update later; do not add fixture-specific rules in core code.

### 1.5 Accurate failure taxonomy

Update `harness/invariant/execution.py::baseline_failure_kind` and related
reporting:

- distinguish `collection` (`ERROR collecting`, parametrize/fixture collection
  errors) from `import` (`ModuleNotFoundError`/`ImportError`);
- add `syntax`, `collection`, `import`, `assertion`, `exception`, `timeout`,
  `flaky`, `guard`, `other`;
- record `collection_error` in baseline summaries and top-level failure-kind
  histograms;
- keep old strings/backward-compatible summary keys where required.

Acceptance:

- H14 malformed parametrize collection error is reported as `collection`, not
  `import`.
- Existing import/pytest tests continue passing with extended expectations.

---

## Phase 2: Improve bounded public-only recovery

### 2.1 Richer public diagnostics

Extend `harness/invariant/support/static_recovery.py` diagnostic formatter:

- include bounded offending test name, rule, line/row, and safe public code
  excerpt for structural/schema errors;
- include exact required row shape/parameter count and allowed public
  modules/symbols where applicable;
- deduplicate and cap excerpts; explicitly label that no implementation was
  inspected/executed;
- leak-guard tests assert no gold/test/probe/mutant/baseline output tokens in
  recovery messages.

### 2.2 Structured parametrize case schema + deterministic rendering

Extend the blind test JSON schema to support structured matrix cases:

```json
{
  "name": "test_matrix",
  "kind": "property",
  "intent": "I1:clause:1",
  "covers": ["I1:clause:1"],
  "group": "matrix",
  "parametrize": {
    "params": ["entries", "expected"],
    "rows": [
      {"args": [[["A", 50], ["B", -50]], {"A": 50, "B": -50}],
       "id": "mixed"}
    ]
  },
  "code": "def test_matrix(entries, expected): ..."
}
```

Add `render_parametrized_test(...)` (or equivalent) that deterministically
renders valid `@pytest.mark.parametrize` decorator code from the structured
rows when supplied, preserving the model's body; validate rendered AST with all
static gates. `code` remains supported for backward compatibility, and
conflicts between `parametrize` and existing decorator code are rejected
explicitly.

Recovery for `parametrize_row_shape` asks for corrected structured
`parametrize` rows; renderer prevents repeated malformed row syntax (5→6→6
shape failure).

### 2.3 Patch-only recovery mode

Extend recovery response handling with a second JSON mode:

```json
{
  "patches": [
    {"name": "test_zero_sum_with_multiple_accounts_parametrized",
     "code": "...complete corrected function/decorator..."}
  ]
}
```

- Apply only named test replacements; preserve all untouched tests exactly.
- Validate patch names exist and resulting suite parses/statisfies static gates;
  if malformed, fall back to complete JSON parsing (still bounded).
- Record `recovery_strategy: "patch"|"full"` and changed tests.
- This avoids reserializing unrelated tests and prevents accidental drift.

### 2.4 Fresh-regeneration fallback on repeated diagnostics

When iterative repair repeats the same blocking diagnostic or reaches no
progress before max rounds:

- attempt one fresh generation from the original public prompt with a compact
  restatement of the failed public constraints (no held-out info);
- validate both candidates with public gates;
- pick a public-valid candidate; if neither valid, fail closed and report both.
- Keep these attempts separately recorded (`fresh_fallback`) and bounded.

### 2.5 Safe deterministic public normalizations

Implement only mechanical transformations with unique unambiguous public
evidence:

- exact AST duplicate merge (already exists);
- contract-only import remapping when an unknown from-import module/symbol
  uniquely resolves to one public contract module/symbol;
- metadata normalization only when diagnostic supplies exact allowed IDs;
- never rewrite assertions, expected values, exceptions, or behavior.
Record every normalization as changed tests with rule names.

### 2.6 Recovery self-check and schema guidance

Update the blind generator prompt/JSON schema with:

- explicit requirement that literal parametrize rows are tuples/lists with
  exact `len(params)` values or structured `parametrize` objects;
- short self-check checklist (imports from public contract, metadata IDs,
  fresh state per row, declared exceptions only);
- recovery instructions include an exact valid target shape and prefer
  patch-only fixes.

Use `static_recovery` reports to track:
`extra_attempts`, `recovered`, `exhausted`, `changed_tests`,
`recovery_strategy`, `fresh_fallback`, diagnostic rules.

Acceptance:

- H14-style malformed row is repaired via structured rows or patch-only
  recovery in unit/fake controls.
- Repeated invalid replies stop and exhaust fail-closed; no unbounded calls.
- Recovery prompts remain public-only and pass leakage audits.
- Existing no-recovery one-shot path and report schemas remain compatible.

---

## Phase 3: Fix rubric semantic false negatives

### 3.1 Problem framing

H2/H14 rubric failures are grader lexical false negatives, not missing
implementation behavior or missing model specification:

- `minimum is omitted`/`minimum=0` should satisfy default-minimum obligation;
- `sum to zero is still present`/`include even when total zero` should satisfy
  zero-total retention;
- `A-Z and 0-9`/`ASCII letters and digits` should satisfy alphanumeric charset
  validation.

Do not fix this by adding H2/H14-specific strings to fixture clause lists.

### 3.2 Generic structured/semantic fact matching

Extend `harness/design/contract_eval.py` and grading helpers with generic
concept/relation normalization:

- **Default concept:** detect default semantics from `omitted`, `default`,
  `if missing`, `= <literal>`, `when not supplied`, `keyword-only default`;
  match default-value facts structurally rather than literal word lists.
- **Character-set concept:** map range forms (`A-Z`/`0-9`, `a-z`), character
  class nouns (`ASCII letters/digits`, `alphanumeric`, `alphanumeric ASCII`)
  to one normalized charset concept.
- **Presence/retention concept:** map `sum to zero + still present/included/
  kept` to a zero-value-retention fact; zero total presence is a property of
  the result map, not a conjunction of harvested phrases.
- **Exception/condition concepts:** normalize `raises/rejects/must` and explicit
  exception class names into structured pairs.
- Keep any semantic-judge/LLM fallback diagnostic-only/corroborative; never let
  it override structured/executable gates.

Add paired controls with synthetic contracts/invariants using unrelated
identifiers and multiple paraphrases, plus near-miss false-positive controls
(e.g., “defaults to omitted” nonsensical/incorrect semantics; “zero totals are
dropped” must fail retention; “accepts all characters” must fail charset).

### 3.3 Grading/report consistency

- Ensure `clauses` and `obligations` grading cannot disagree on the same
  concept (H2 contract `clauses.ok=true` while obligation `clause_ok=false` is
  investigated).
- Record semantic concept facts/missing concepts in report diagnostics rather
  than only phrase lists.
- Add A/B control re-scoring of saved H2/H14 live runs to verify rubric false
  negatives disappear without accepting invalid behavior descriptions.

Acceptance:

- Valid H2/H14-equivalent paraphrases pass contract/invariant rubric.
- Invalid statements that omit default/charset/zero-retention semantics still
  fail with expected classes.
- No fixture-specific symbol/phrase hunks in core grading code.

---

## Phase 4: Flags, diagnostic-only exhaustion evaluation, and reporting

### 4.1 Existing flags

Document existing controls (already implemented):

- `--invariant-recovery none|static`
- `DESIGN_HELDOUT_INVARIANT_RECOVERY=none|static` (default `none`)
- `DESIGN_HELDOUT_STATIC_RECOVERY_ROUNDS` (default 2)
- `--features` / `DESIGN_HELDOUT_INVARIANT_FEATURES` for
  prompt/card/obligations/conformance/sizing.

Add optional CLI `--static-recovery-rounds N` mapping to the env for live/bench
runners.

### 4.2 Diagnostic-only evaluation of exhausted recovery

Add opt-in flag:

- `--evaluate-exhausted-recovery`
- `DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY=1`

Behavior when static recovery is exhausted:

1. Do **not** freeze as a valid blind submission and keep `pass=False`,
   `strict_pass=False`, `salvaged_tests=0`.
2. If flag enabled, materialize the final generated/rejected tests in the
   evaluation workspace anyway (evaluation-only, never model feedback) and run
   baseline/coverage/mutation/validation.
3. Mark:
   - `diagnostic_only=True`
   - `execution.diagnostic_only=True`
   - `execution.verdict="invariant_static_recovery_exhausted_diagnostic"`
   - preserve `invariant_static_recovery_exhausted` outcome/failure reason;
   - report per-test baseline/mutation/coverage and rejected diagnostic details.
4. Never feed those evaluation results to the model or change generation
   prompts; do not include diagnostic-only cases in passed/strict pass counts.
5. Summary adds `diagnostic_only_cases`, `diagnostic_only_baseline_pass`,
   `diagnostic_only_mutation_scores`; existing pass semantics unchanged.

Tests:

- exhausted artifact with flag off skips evaluation as today;
- flag on evaluates artifact and records baseline/mutation/coverage but
  `pass=False` and no subsequent chat call/feedback;
- prompt sink/leak audit remains clean;
- summary pass counts exclude diagnostic-only cases.

---

## Phase 5: Prevent runtime/environment failures

### 5.1 Static determinism/environment guards

Add or extend AST guards (`prompts.py::ast_problems` or
`harness/invariant/support/test_quality.py`):

- reject/flag non-injected wall-clock use (`time.sleep`, `datetime.now`,
  `time.time`) where contract requires injected clock/sleep or purity;
- flag real network/socket/HTTP calls (existing banned imports plus call
  attribute guards);
- flag `random` use without local seeded `random.Random(...)` where
  determinism is required;
- flag `os.environ` reads/writes and real filesystem writes outside
  `tmp_path`/`tempfile`;
- flag mutable module-level state and mutation of outer objects inside
  parameter/loop rows (`loop_mutates_outer_object` can graduate from warning to
  blocking only with positive controls);
- validate fresh-state-per-row patterns where stateful contract objects are
  created before loops.

Keep false-positive controls: injected fake clocks/callables, `tmp_path`, and
explicit deterministic seeded generators must pass.

### 5.2 Harness/test isolation hardening

- Verify each generated test runs in a fresh subprocess and clean scratch
  workspace (existing behavior); add explicit regression controls for module
  cache/global-state leakage.
- Pin deterministic pytest subprocess environment (`PYTHONHASHSEED=0`, no user
  site, UTF-8, isolated temp root, no network) where model/environment permits.
- Rerun baseline passes for flakiness (already present); classify `flaky`
  separately and never include flaky tests in mutation scoring.
- Add `collection` observation path that captures pytest collection errors
  separately from import failures.
- Improve baseline failure messages to distinguish environment setup failure vs
  test behavior failure.

### 5.3 Prompt/contract prevention guidance

- Blind test prompt explicitly requires:
  - fresh object/state per parametrize row and loop iteration;
  - no shared mutable globals/caches;
  - inject clocks/sleep/transport/client fakes from contract protocols;
  - use tmp_path/tempfile; no network; deterministic ordering/sorting;
  - exact declared exceptions and returns.
- Contract/card rendering highlights injection protocols and side-effect rules.
- Add regression checks on prompt content and outputs for no fixture leakage.

Acceptance:

- Synthetic nondeterministic/time/network/global-state tests are caught
  statically or fail with accurate taxonomy, while valid injected/tmp/deterministic
  tests pass.
- H14 collection error remains `collection`, not `import`; no collection errors
  reach baseline in recovery-enabled runs when static validation catches them.

---

## Phase 6: Tests, controls, and A/B validation

### 6.1 CPU regression suites

Add/extend:

- `tools/test_invariant_pytest_static.py`: valid/malformed parametrize rows,
  duplicate tests, fixtures/marks, `pytest.param`, collection taxonomy.
- `tools/test_invariant_protocol_fake_checks.py`: protocol fake method
  validation positive/negative controls.
- `tools/test_invariant_test_quality.py`: contradiction detection, assertion
  evidence, missing declared failure warning.
- `tools/test_invariant_static_recovery.py`: richer diagnostics, structured
  parametrize rendering, patch-only recovery, fresh fallback, repeated/no
  progress, leakage checks.
- `tools/test_contract_rubric_semantics.py`: generic synonym/paraphrase/
  near-miss controls for defaults/charsets/zero-retention and consistency
  between clauses/obligations.
- `tools/test_invariant_diagnostic_eval.py`: exhausted flag off/on semantics,
  no pass counting, no feedback.
- `tools/test_invariant_runtime_guards.py`: time/network/random/env/global-state
  positive/negative controls and failure taxonomy.
- Extend `test_design_heldout_bench.py`, `test_blind_evaluation.py`,
  `test_design_heldout_hardening.py`, `test_invariant_tests.py` for schema and
  flag backwards compatibility.

### 6.2 A/B plan

CPU/fake A/B controls first:

- compare one-shot vs static recovery vs static recovery + structured
  parametrize vs patch-only/fresh fallback on synthetic malformed cases;
- compare semantic rubric normalizer vs old grader on saved H2/H14 outputs and
  synthetic paraphrase/negative controls;
- verify all gates on gold/reference tests and saved blind outputs (no
  baseline-clean false blocks).

Optional live GPU A/B via `gpuq` only after CPU gates pass:

- same representative subset H1/H2/H14 or expanded frozen subset;
- feature cells: `all + recovery none`, `all + recovery static`,
  `all + recovery static + structured/patch recovery`, plus diagnostic-only
  exhausted flag where applicable;
- report pass/strict, planner satisfied, contract/invariant rubric,
  baseline-clean ratio, gate caught/blocked, recovery attempts, recovered/
  exhausted, diagnostic-only baseline/mutation, failure taxonomy;
- do not edit task/fixtures while a sweep is queued/running.

Acceptance criteria:

- **Detection:** malformed parametrize/collection, fake protocol mismatch,
  static contradictions, and nondeterministic runtime patterns are caught
  with paired positive controls passing.
- **Recovery:** H14-style row-shape diagnostics are repaired through structured
  rows or patch-only mode in fake controls; persistent failures stop bounded and
  fail closed; recovery prompts contain no hidden data.
- **Rubric:** H2/H14-equivalent correct paraphrases pass; near-miss invalid
  statements fail; no new fixture-specific phrase entries.
- **Flags:** recovery remains opt-in; diagnostic-only exhausted flag evaluates
  for diagnostics only and never counts as pass.
- **Prevention:** environment/runtime failures are prevented or accurately
  classified; collection errors never masquerade as import errors.
- **Compatibility:** existing result/summary keys preserved; legacy
  `test_aware`/one-shot blind behavior unchanged by default; all CPU gates,
  purity, oracle hygiene, ratchet, task lint, and 24/24 blind selftest pass.

## Implementation status (2026-12-28)

Implemented all phases except the optional expanded live GPU A/B:

- `harness/invariant/support/pytest_static.py`: duplicate defs, parametrize
  schema/rows/params/ids, `pytest.param` shape, fixture/argument validation
  with line/excerpt diagnostics.
- `harness/invariant/support/runtime_guards.py`: blocks direct wall-clock/sleep
  nondeterminism; warns on environment/random/IO/module-mutable-state hazards
  with injected clock/seeded-Random controls.
- `harness/invariant/support/test_quality.py`: literal-call contradiction
  blocking, weak-assertion-evidence warnings.
- `harness/invariant/support/public_rules.py`: safe allow-listed public
  `rules.formula`/`examples` evaluator checks direct and parametrize literal
  cases; unsafe expressions ignored without execution.
- `tools/design_contract.py`: preserves optional public `rules`/`examples`/
  `formula` export fields; module remains at the 1,000-line cap.
- `buildchain/design_heldout_public_rules.py`: frozen public contract rule/
  example metadata for deterministic pure exports across H2/H7/H8/H9/H10/H12/
  H14/H16/H18 (verified against gold reference controls); `discover_cases`
  attaches it, `tools/design.py::CONTRACT_SYS` guides optional planner emission,
  and `design_heldout_freeze.json` was deliberately updated.
- `harness/invariant/support/test_preprocess.py`: structured parametrize
  rendering and unambiguous contract-only import module remapping.
- `harness/invariant/support/public_validator.py`: composite public validator
  combining preprocessing, guards, pytest static, runtime guards, test quality,
  public rules, sizing and conformance with deduplicated diagnostics.
- `harness/invariant/support/contract_conformance.py`: local protocol fake
  method/signature validation from public protocol metadata.
- `harness/invariant/support/static_recovery.py`: line/excerpt diagnostics,
  structured processed tests, patch-only recovery, fresh-regeneration fallback,
  bounded/stopped repeat handling and strategy metadata.
- `harness/invariant/prompts.py`: structured parametrize schema and self-check
  guidance in blind prompt.
- `harness/invariant/execution.py`: separates `collection` and `syntax` from
  `import` failure taxonomy.
- `harness/design/contract_eval.py` + bench `match_clauses`: generic semantic
  expansion for default/minimum omitted literals, ASCII letter/digit charsets,
  and zero-sum presence/retention with negation controls; no fixture-specific
  phrase additions.
- `buildchain/design_heldout_bench.py` + live runner: `--static-recovery-rounds`,
  `--evaluate-exhausted-recovery` / env diagnostic-only evaluation, report
  and summary diagnostic-only fields; no held-out feedback; pass/strict-pass
  excluded for diagnostic-only.
- New suites: `test_invariant_pytest_static.py`,
  `test_invariant_runtime_guards.py`, `test_invariant_test_quality.py`,
  `test_invariant_protocol_fake_checks.py`, `test_invariant_public_rules.py`,
  `test_invariant_test_preprocess.py`, `test_invariant_diagnostic_eval.py`,
  `test_contract_rubric_semantics.py`, plus extended recovery/hardening/
  invariant tests.

Verification:

- `tools/run_cpu_checks.py --with-invariants`: **856 passed**
- `tools/test_blind_evaluation.py` + `tools/test_design_heldout_bench.py`:
  **24 passed** (includes full 24-case blind selftest)
- purity/oracle hygiene/onboarding docs: **11 passed**
- quality ratchet clean; task linter ok.

Saved-output rubric re-score of the earlier recovery run:

- H14 contract/invariant now both **1.0** (previously failed zero-total and
  alphanumeric wording).
- H2 invariant now **1.0** (previously failed default-minimum wording).
- H2 contract improved to **0.938** but still fails `raises` because the
  model contract actually added extra `TypeError` that the reference contract
  does not declare; that is a genuine contract mismatch, not a wording false
  negative.

Optional expanded live GPU A/B was executed:

- **Full 3-case hardening A/B** (`job-731cfbb2`, cases H1/H2/H14, one-shot
  vs static recovery+diagnostic-only): one-shot **1/3 strict pass** (H1) with
  **1** static-validation failure (H2 public formula mismatch); static
  recovery **0/3 pass** (H1 sampling baseline failure 16/18, H2 contract
  example/formula deadlock + Windows coverage path-length error, H14
  duplicate-intent recovery exhaustion with diagnostic-only evaluation 2 cases;
  `static_recovered_cases=2`, `static_recovery_exhausted_cases=2`,
  `static_recovery_extra_attempts=20`). This exposed and led to fixes:
  stateful-method contradiction false positives (first run), formula-over-stale-
  example precedence, and relative coverage-runner paths for long Windows roots.
- **Focused H2 rerun after fixes** (`job-c74daa57`): one-shot **0/1** (stopped at
  `invariant_static_validation_failed` from public formula mismatch), static
  recovery **1/1 strict pass** (contract/invariant/coverage 1.0, baseline 18/18,
  mutation 1.0, `static_recovered_cases=1`, 5 extra attempts: 2 invariants
  recovered by patch-only, 1 by fresh fallback). This demonstrates the intended
  public-rules + static-recovery path on a semantic formula case.

Public contract rule metadata was also attached to frozen gold contracts for
9 deterministic cases (`buildchain/design_heldout_public_rules.py`), verified
against gold implementations with zero example mismatches, added to planner
prompt guidance (`CONTRACT_SYS`), and `design_heldout_freeze.json` was
deliberately updated (freeze verification passes).

The full 3-case A/B still shows recovery is not a uniform pass-rate win: it can
recover a formula case cleanly (H2 focused) while another sample can consume
more attempts and fail baseline on different semantic mistakes (H1 full A/B).
Diagnostic-only evaluation for exhausted artifacts works as designed and
preserves no-pass/no-feedback semantics.
