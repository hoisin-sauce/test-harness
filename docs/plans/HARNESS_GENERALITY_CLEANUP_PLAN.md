> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel runs. This page is an implementation plan/evidence note, not the canonical onboarding or operating rules.

# Harness Generality Cleanup Plan

Date: 2026-12-30
Scope: `Z:\ivy-harness\research\bench\whack-arch\harness` (plus regression tests
under `tools/` and benchmark-only compatibility checks under `buildchain/`).
Status: planned follow-up to the whole-suite generality review (three parallel
read-only subagent audits of invariant support, audit/generation, and
harness-wide leakage/overfit).

## 1. Objective

Remove benchmark/task-shaped heuristics and fixture-specific vocabulary from
the core harness, and replace duplicated phrase-matching logic with shared,
structured, fail-closed contract/test analysis. The goal is that the harness
handles arbitrary Python libraries with the same semantics, diagnostics, and
false-positive safeguards currently tuned around the H1-H24 held-out cases.

## 2. Non-negotiables

- Held-out generation, static recovery, audit, and evaluation remain blind; no
  hidden tests, gold files, mutants, baseline tails, or evaluation feedback in
  prompts or recovery.
- Core `harness/` stays generic: no held-out case IDs, package/symbol names,
  benchmark clause phrases, or example-specific literals in code, comments, or
  docstrings.
- Public-only inputs for all validators; structured contract/invariant metadata
  is preferred over free-text keyword matching.
- Fail closed / skip ambiguous prose rather than guessing; blocking diagnostics
  only for deterministic, explicitly stated public constraints; heuristic
  families emit warnings.
- Preserve CLI/env/result schemas: new fields/diagnostics additive only.
- Source-derived self-mutation smoke stays opt-in/default off and only runs
  when source is visible (`include_source=True`); never in the blind path.
- Existing positive controls and valid suites must remain unblocked; no
  weakening of strong checks just to remove false positives.
- Do not edit harness/task data while a sweep is queued or running.
- Every work package lands with synthetic CPU regression tests; never test
  harness behavior only against benchmark fixture-shaped contracts.

## 3. Review Findings to Eliminate

### 3.1 Direct/idiosyncratic fixture coupling
1. `deterministic_semantics.py` comment names a held-out case/symbol
   (`H3 slugify`).
2. `case_obligations.py` has H4/H5-shaped blocks: `RETRYABLE(...)`,
   `2xx/3xx/4xx/5xx`, `window*index`, denied-call quota; and H6/H9/H14/H19
   container/row/pair rules keyed to `matrix`, `ragged`, `two-element`,
   `equal-length`; and H10/H15/H18/H20/H23 digit/leading-zero examples
   (`Arabic-Indic`, `'01'/'00'`).
3. `case_coverage.py` has fixture-specific decisiveness rules/comments for
   empty rows, string-row equal length, pair arity, and `[.:]` leading-zero
   splitting.
4. `deterministic_semantics.py` hardcodes `"start <= end"`, narrow
   `_ALL_DIGITS_RE`/exclusion word lists, and phrase-specific pair/row checks.
5. `harness/design/contract_eval.py` semantic alias tables mirror specific
   contract clause alternatives (charset/zero-retention wording) and are keyed
   to exact phrase patterns.
6. `harness/invariant/prompts.py` generator system prompts enumerate fixture
   edge classes (`floor/clamp/fallback`, non-ASCII digit rules, exact-length
   +/-1, etc.) and carry a concrete synthetic API exemplar.
7. Smaller vocabulary leaks in comments/prompts: `invariant_retry_prompt.py`
   (`ordered sequence/index clamping`, `attempt counts`),
   `harness/phase/semantic_gate.py` (`pinned fields`),
   `invariant_clause_split.py` benchmark-count comments.

### 3.2 General correctness/generality defects
1. `test_audit.py`: substring `returns None` detection; missing `try/except`
   exception-check detection; contradictory dropped-test protection for
   un-split multi-function entries; corpus omits dict keys/scalars;
   parametrize parser misses keyword/constant/computed forms; rejection
   authority is bag-of-words; semantic signatures only read `signature`;
   mutating-method verb list is incomplete; retry metadata bookkeeping.
2. `case_obligations.py`: `default_decisive` emitted for formula-independent
   defaults (unsatisfiable blocking obligation); loose `must`/`bool` triggers;
   prose `function`/`callback` marks strings as callable; incomplete word
   table/range grammar; numeric bounds can bleed from invariant prose.
3. `case_coverage.py`: local scalar assignments, module-level case tables,
   keyword-form parametrize and `pytest.param` forms unresolved; any `try`
   treated as negative and overbroad helper-name substrings; class tests
   skipped; obligation cap can overflow across invariants.
4. `deterministic_semantics.py`: `allow_tuple` unused/list-only accepts tuple
   contradiction; common `(key, value)` tuple descriptions misclassified;
   `None`/non-empty false positives; class tests skipped; invariants argument
   unused by descriptor checks.
5. `test_preprocess.py`: split only module-level test functions (not `Test*`
   class methods); prelude copies comments/helpers/module-level side effects
   into every child; import normalization only handles parent→submodule
   direction and host-environment `find_spec`; structured parametrize fallback
   can attach metadata to the wrong test.
6. `pytest_static.py`: fixed fixture allowlist (`mocker`, etc.) and only
   module-level tests checked.
7. `static_recovery.py`: patch application all-or-nothing/unvalidated; does not
   split sibling tests or validate each patch independently.
8. `public_validator.py`: case coverage implicitly enabled by any unrelated
   true feature flag; single-dict `invariants` shape not normalized.
9. `public_rules.py`: skips loops/try/if branches; `_parametrize_cases` misses
   `pytest.param`; formula binding skipped when any omitted default is
   non-literal; dead helper.
10. `contract_conformance.py`: protocol binding assumes
    `param_name == protocol_owner`; exception context is contract-global;
    exception parent table incomplete; module allowlist substring-based.
11. `prompts.py`: `ast_problems` case-sensitive raises/warns and tautology
    gaps; module-wide `bound` in import normalization; broad/brittle
    `_guarded_fallback_assert`; string-unaware JSON bracket repair.
12. `invariant_source_mutants.py`: UTF-8 byte/char offset bug; target without
    `module:symbol` yields empty scope; normalization mutations skipped when
    scoped; text edits hit comments/strings; batch mutants lack reference
    baseline; repair skips full public validation; decorators included;
    broad exception swallowing.
13. `execution.py`: syntax-error classification case sensitivity; smoke
    repair accepted only if test list grows.

## 4. Target Architecture

Introduce one public, structured constraint model and shared test AST
analysis layer consumed by obligations, coverage, deterministic semantics,
public rules, and contract conformance:

- **`harness/invariant/support/constraint_model.py`** (new):
  - Parse contract parameter descriptors, signatures, raises, rules/formulas,
    exported constants, and invariant statements into typed constraints:
    - scalar types (int/float/bool/str/None/callable/container);
    - numeric bounds/ranges (symbolic/structured operators, not hyphen regex);
    - string format constraints: length exact/min/max, charset classes
      (ASCII/lower/upper/digits/letters/whitelist/blacklist), empty/whitespace,
      leading-zero policy, component separators;
    - container schema: outer kind/accept-list-tuple, element type, arity,
      nested kind, row schema, equal-length/non-empty/unique, ordered-pair
      predicate;
    - defaulted parameters and formula parameter references;
    - documented exception classes and rejection provenance per symbol;
    - enum/status/value classes from structured constant exports
      (`value`/`value_kind`) when available.
  - Every constraint carries `evidence` and `confidence` (`structured` vs
    `prose`); unsupported prose yields no blocking obligation.
  - Provide `parse_param_constraints(entry, invariant)` and normalized
    contract lookup used by all support modules.
- **Shared test observation layer** (extend/move from `case_coverage`):
  - One collector for aliases, imports, class instances/methods, nested
    helpers, local assignments (scalars and containers), loop/parametrize
    tables (inline, module constant, keyword form, `pytest.param`),
    assertions, and negative contexts.
  - One classifier for exception-context checks (`pytest.raises`,
    `assertRaises*`, `try/except` matching documented exceptions) and
    assertion expected-value extraction.
  - Walk module-level test functions and `Test*` class methods uniformly.
- **Shared contract text resolution** for semantic/audit helpers:
  - Exact corpus = canonical JSON (keys+scalars) + spec + invariant
    statements/oracles.
  - Structured concept extraction for semantic rules; no fixture alias tables.
- **Purity gate**: static scan of all `harness/**/*.py` including comments and
  docstrings against dynamic H1-H24 fixture tokens/package/symbol names,
  clause alternatives, and near-fixture phrases.

## 5. Work Packages

### WP-G1 — Purity and fixture-specific removal (highest priority)
Files:
- `harness/invariant/support/deterministic_semantics.py`
- `harness/invariant/support/case_obligations.py`
- `harness/invariant/support/case_coverage.py`
- `harness/design/contract_eval.py`
- `harness/invariant/prompts.py`, `invariant_retry_prompt.py`,
  `momentum` phase prompt modules
- `tools/test_harness_purity.py`, `tools/test_oracle_free_hygiene.py`

Changes:
1. Remove explicit case/symbol comment and fixture examples from code/docs.
2. Delete H4/H5-specific status/window blocks, H10/H15/H18/H20/H23
   digit/leading-zero example lists, and fixture-specific decisiveness comments;
   replace with calls to the structured constraint model (WP-G2).
3. Replace `contract_eval` alias tables/triggers with structured concept
   extraction over parsed facts (charset classes, zero-total retention);
   preserve generic synonyms only through typed parsers, not clause clones.
4. Reword generator systems to abstract rules (“cover each stated constraint
   class and boundary”; “default must be decisive when it affects the result”)
   without enumerating fixture edge classes. Keep `GOLD_EXEMPLAR` structural or
   remove concrete API bias.
5. Clean smaller prompt/comment leaks (`ordered sequence/index clamping`,
   `pinned fields`, benchmark-count comments).
6. Extend purity tests to scan **all** `harness/**/*.py` files (comments and
   docstrings included):
   - load fixture tokens from `buildchain/design_heldout_*` and
     `design_heldout_vocab.json`.
   - add negative assertions for characteristic fixture phrases/clauses.
   - fail if any harness string/comment matches.

Acceptance:
- Purity scan: 0 hits across all `harness/`.
- No fixture-shaped words in generator system prompts.
- Existing CPU tests still pass.

### WP-G2 — Structured constraint model and shared parsers
Files:
- new `harness/invariant/support/constraint_model.py`
- shared observation/collection extraction helper (move/refactor from
  `case_coverage.py`)
- `harness/invariant/support/public_validator.py`

Changes:
1. Implement typed constraints with evidence/confidence; support structured
   contract fields first, conservative regex/grammar fallback second.
2. Implement generic descriptor grammar:
   - type tokens and explicit negatives/allowances;
   - bounds/ranges with operators, `between X and Y`, `X to Y`, `in X..Y`;
   - exact/at-most/min/max length including digit words;
   - charset classes and format templates;
   - container/pair/row schema including tuple-of-pairs and dict/pair forms;
   - callable detection only from explicit type/kind (“callable/function
     object”), not prose “function name/URL”;
   - defaulted parameters and formula variable references.
3. Normalize both dict/list `parameters`, signatures, `defaults`,
   `keyword_only`, and `invariants`/`invariant` shapes.
4. Build shared test observation collector with local constants, module tables,
   keyword parametrize, `pytest.param`, class methods, nested helpers, and
   documented-exception negative contexts.
5. Explicit feature gating in `public_validator`: `case_coverage` only runs
   when explicitly enabled or when invariants are present and feature map
   uses the documented default (no accidental activation from unrelated
   flags).

Acceptance:
- Unit tests for generic neutral contracts covering each constraint type and
  parser form.
- No task/fixture vocabulary in new module.
- Existing 69/0 false-positive probes and gold coverage remain green.

### WP-G3 — Fail-safe obligations and case coverage
Files:
- `case_obligations.py`, `case_coverage.py`, `contract_card.py`,
  `public_validator.py`

Changes:
1. Emit `default_decisive` only if a structured formula references the
   parameter; probe multiple candidate values; otherwise emit warning/skip.
2. Type/negative obligations require explicit per-parameter rejection
   evidence (structured raises/constraint); prose-only families become
   warnings.
3. Replace fixture example strings in obligations with generic messages
   (derive representative values dynamically from constraint class/contract,
   no fixed script examples).
4. Unified negative-context classification and unambiguous missing-value
   diagnostics; unresolved values skip rather than block.
5. Walk all test functions including class methods; fix obligation cap logic.
6. Every coverage family derives from structured constraints; ambiguous prose
   produces warning/skip with explicit evidence field.

Acceptance:
- Neutral synthetic contracts pass/flag as expected with no false blocking.
- `case_coverage` never blocks a valid test whose argument value cannot be
  statically resolved.
- Gold/reference coverage remains 24/24.

### WP-G4 — Audit, patch integrity, and scorebook correctness
Files:
- `harness/design/test_audit.py`

Changes:
1. Replace `_entry_returns_none` substring logic with structured `returns`
   first and word-boundary/negation-aware prose parsing; require
   unambiguous unconditional return for deterministic contradictions.
2. Add AST detection for `try/except SpecificError` rejection checks in
   precheck, weakening/semantic-change deltas, derivation requirements, and
   new-raise authority; normalize with `pytest.raises`/`assertRaises*`.
3. Fix dropped-test protection:
   - normalize/split tests at audit entry (incl. `Test*` classes);
   - reject only genuinely dropped original test functions and include names;
   - allow target+sibling preserved patches or auto-apply target only.
4. Build `_spec_corpus` from canonical JSON (keys+scalars), spec, invariants;
   keep exact vs tentative paraphrase rules; tentative findings cannot drive
   revision when guard is disabled/unparsed.
5. Share parametrize parser supporting keyword forms, module constants,
   `pytest.param`, computed/literal rows; handle all row columns in bound
   conflicts using structured bounds.
6. Replace bag-of-words rejection authority with structured symbol/parameter/
   constraint identity matching + generic rejection vocabulary; support
   “must be/otherwise/at least/at most/fails/cannot” phrasings.
7. Parse semantic signatures from structured fields; derive stateful/mutating
   risk from contract kind/behavior plus broad verb list.
8. Normalize retry bookkeeping into the same rejected/verdict metadata;
   preserve model coverage entries over fallback zero-assertion traces.
9. Keep guard-on fail-closed defaults; add tests for absent/paraphrased quote,
   try/except authority, multi-function split, dropped sibling protection.

Acceptance:
- All existing audit tests pass; new synthetic tests cover every fix.
- No valid finding lost merely because it quotes a JSON key/scalar.
- No patch can silently delete an unrelated test function.

### WP-G5 — Semantic/public rule/conformance hardening
Files:
- `deterministic_semantics.py`, `public_rules.py`, `contract_conformance.py`,
  `prompts.py`, `execution.py`

Changes:
1. Move descriptor checks to shared constraint model; remove `"start <= end"`
   literal and exclusion word lists; resolve `(key,value)` tuple-pair forms;
   honor `allow_tuple` and explicit list/tuple acceptance.
2. Scope `None`/non-empty checks to the parameter’s own type/allowance and
   signature defaults; normalize invariants shape; use invariants constraints
   where applicable.
3. `public_rules`: handle reversed comparisons, safe `try/else` and loop
   bodies, `pytest.param` rows, default binding only for formula-needed
   parameters, remove dead helper.
4. `contract_conformance`: per-symbol exception provenance and allowed classes;
   complete/derive builtin exception hierarchy; protocol linkage from explicit
   parameter type/metadata or semantic name matching; module allowlist from
   contract module paths/workspace layout rather than substring text.
5. `prompts.ast_problems`: case-insensitive raises/warns; constant-expression/
   truthiness tautology coverage; narrow `assert False` fallback to branches
   dependent on an exercised call/exception.
6. `prompts.normalize_test_imports`: scope-aware bound names and all target
   files; `json_obj_lenient` quote/escape-aware bracket repair.
7. `execution.baseline_failure_kind`: case-insensitive syntax/collection
   classification before import markers; accept smoke repair when validation
   passes and score/content improves, not only when length grows.

Acceptance:
- Generic neutral fixtures for formulas, classes, exception hierarchy,
  protocols, imports, and assertions pass.
- No regressions in public-validation false-positive probes or full invariant
  tests.

### WP-G6 — Preprocess, collection, recovery, and source-mutation robustness
Files:
- `test_preprocess.py`, `pytest_static.py`, `static_recovery.py`,
  `invariant_source_mutants.py`

Changes:
1. `split_multifunction_tests`: handle `Test*` classes; preserve comments/
   helpers in correct chunks; avoid duplicating module-level side-effect
   statements; exact-name matching for structured parametrize; guard
   SyntaxError fallback.
2. `normalize_contract_imports`: use contract module list + workspace package
   layout (parent and submodule both directions); remove host-environment
   `find_spec` dependence; skip real unrelated top-level packages only via
   workspace/contract evidence.
3. `pytest_static`: collect fixtures from conftest/imported test modules/
   class scope; unknown possible project fixtures become warnings where
   appropriate; inspect `Test*` class methods for collection rules.
4. `static_recovery._apply_patch_response`: validate per patch, split/check
   target names, apply valid patches independently, report rejected patches,
   clear stale structured metadata, run AST/public validation.
5. `invariant_source_mutants`: UTF-8 byte-aware spans; parse target symbols via
   `target_files`/module public scope; AST-based normalization mutations not
   skipped by scoping; exclude decorators; reference batch baseline and
   timeout/infrastructure distinction; repair through full public validator
   and continuation-aware chat wrapper; avoid broad exception swallowing.

Acceptance:
- Synthetic multi-class tests, conftest fixtures, non-ASCII source, target
  paths without colon, slow batch suites, and malformed recovery patches all
  covered by CPU tests.
- Smoke remains opt-in/default off and non-blind only.

### WP-G7 — Purity/genericity regression suite
Files:
- `tools/test_harness_purity.py`
- `tools/test_oracle_free_hygiene.py`
- `tools/test_invariant_case_coverage.py`
- `tools/test_invariant_deterministic_semantics.py`
- `tools/test_contract_rubric_semantics.py`
- new `tools/test_harness_generality.py`

Changes:
1. Dynamic fixture-token/clause loader from `buildchain/design_heldout_*`
   and `design_heldout_vocab.json`; scan all `harness/**/*.py` including
   comments/docstrings.
2. Replace fixture-shaped tests in `tools/` with neutral synthetic contracts
   (and add negative controls confirming generic behavior works under
   paraphrases not present in fixtures).
3. Add AST-level checks that no harness module contains fixture package/symbol
   names, characteristic phrases, or copied rubric alternatives.
4. Add behavior tests for each genericity fix: structured constraint variants,
   class tests, try/except negations, dropped-test patch cases, UTF-8 mutants,
   target path forms, fixture discovery, recovery patch validation.

Acceptance:
- Purity/generality suite: 0 hits.
- All synthetic genericity tests pass.
- Existing tests preserved with neutral fixtures.

## 6. Sequencing

1. **WP-G1 + G7 purity gate** — immediately remove known violations and make
   regressions visible.
2. **WP-G2 shared constraint model/observers** — foundational; refactor
   `case_obligations`, `case_coverage`, `deterministic_semantics` onto it.
3. **WP-G3 fail-safe obligations/coverage** — reduce false-positive deadlocks.
4. **WP-G4 audit/patch correctness** — highest correctness risk.
5. **WP-G5 public rules/conformance/prompt validators**.
6. **WP-G6 preprocess/collection/recovery/source mutants**.
7. Full CPU suites + fresh H1-H24 sweep for validation.

## 7. Validation and Acceptance

CPU checks after each package:

```powershell
..\whack-26\.venv\Scripts\python.exe -m pytest tools\test_harness_purity.py tools\test_oracle_free_hygiene.py -q
..\whack-26\.venv\Scripts\python.exe tools\run_tasks.py invariants
..\whack-26\.venv\Scripts\python.exe buildchain\verify_public_validation_false_flags.py
..\whack-26\.venv\Scripts\python.exe -m pytest tools\test_design_heldout_bench.py -q
..\whack-26\.venv\Scripts\python.exe -m pytest tools\test_onboarding_docs.py -q
```

Acceptance targets:
- Zero held-out fixture tokens/package/symbol names/clause phrases/comments in
  `harness/` (full-tree purity scan).
- All genericity tests use neutral synthetic contracts and pass.
- `verify_public_validation_false_flags.py`: 69 probes, 0 remaining false
  positives (or expanded probe count with 0 false positives).
- `tools/run_tasks.py invariants`: all pass; design bench self-test 22 pass;
  onboarding docs 5 pass.
- Full H1-H24 sweep: no new baseline/leakage regressions; pass/strict targets
  tracked against baseline 20/24 pass, 11/24 strict; all previously fixed
  false-positive families remain fixed.
- No schema breaks; new diagnostics/metadata additive and deterministic.
- Source-mutation smoke still default off, non-blind only, and not used in
  blind recovery/evaluation.

## 8. Implementation Status (2026-12-30)

Executed the cleanup plan across `harness/` and added purity/genericity gates:

### Completed
- **WP-G1 purity cleanup:**
  - Removed explicit `H3 slugify` comment and fixture-shaped examples from
    generator systems/prompts/comments.
  - Replaced H4/H5-specific status/window branches in `case_obligations.py`
    with structured constraint extraction.
  - Removed fixture-specific prose-literal checks (`start <= end`, digit
    exclusion lists) and redirected descriptor checks through new
    `constraint_model.py`.
  - Reduced `contract_eval.expand_semantic_text` alias tables to compact
    generic concept terms; removed fixture-copied phrase lists.
  - Extended `tools/test_harness_purity.py` with a full-tree `harness/**/*.py`
    scan (comments/docstrings included) against held-out vocab
    packages/symbols/constants/errors and characteristic fixture phrases.
- **WP-G2/G3 constraint model + fail-safe obligations/coverage:**
  - Added `harness/invariant/support/constraint_model.py`: generic type,
    numeric bound/range/word-number, length, charset/empty/whitespace/
    leading-zero, container/pair/row schema, pair ordering relation, and
    callable description parsing with conservative fallback.
  - `case_obligations` uses structured constraints; `default_decisive` only
    when formula references the parameter; type negatives require explicit
    rejection evidence; container/format messages/representatives generic.
  - `case_coverage`: generic digit-run leading-zero check, generic nested/
    row/empty/type tests, nested-helper and class-method scanning, local
    scalar/module-literal/module-constant/keyword-parametrize/pytest.param
    resolution, documented-exception try/except negative contexts, multi-alt
    default sensitivity probing.
  - `deterministic_semantics`: uses constraint model for charset/digits/
    bounds, honors list-vs-tuple acceptance, generic pair ordering and
    `(key,value)` tuple pair detection, class tests scanned.
  - `public_validator`: explicit feature gating for case coverage,
    normalized invariant list shapes.
- **WP-G4 audit/generation integrity:**
  - `test_audit`: structured/word-boundary `returns None` detection with
    negation/conditional guards; try/except rejection checks in precheck,
    weakening/semantic change deltas and derivation requirements; canonical
    JSON corpus including keys/scalars; keyword/constant/pytest.param rows;
    stricter rejection-authority matching; broader semantic signatures and
    mutating verbs; dropped-test protection consistent and multi-function
    entries normalized before audit; tentative quotes only applied with guard;
    retry metadata merged; deterministic fallback no longer overwrites model
    coverage entries.
  - `test_preprocess`: splits module-level functions and `Test*` class test
    methods into one-test-per-entry; fixed submodule import direction and
    structured parametrize exact-name targeting.
  - `pytest_static`: checks `Test*` class methods, local/class fixtures.
  - `static_recovery`: per-patch parse/target validation, applies valid
    patches independently, splits resulting multi-function code.
- **WP-G5/G6 semantic/conformance/mutation hardening:**
  - `public_rules`: class test methods, reversed comparisons, keyword/
    pytest.param rows, non-literal default binding fallback.
  - `contract_conformance`: expanded builtin exception hierarchy, per-symbol/
    invariant exception context for with/try raises, protocol matching by
    parameter descriptor when names differ, normalized invariants shape.
  - `prompts.ast_problems`: case-insensitive raises/warns/assertRaises
    detection; narrowed conditional/orelse/final assert-false fallback;
    scope-aware multi-target import normalization.
  - `execution`: case-insensitive syntax classification, smoke repair accepted
    when improved validation changes tests (not only length growth).
  - `invariant_source_mutants`: UTF-8 byte-aware spans, path-only target
    handling, AST normalization mutations under scoping, decorator exclusion,
    batch reference baseline + infra failure classification, static validation
    of repair-added tests.

### New tests / gates
- `tools/test_harness_purity.py` full-tree fixture-vocab/purity scan.
- `tools/test_harness_generality.py`: neutral synthetic tests for generic
  constraint parsing, try/except + local scalar negative contexts,
  class-based coverage/semantics, keyword parametrize/constants, class
  pytest collection, multi-function splitting.
- `tools/test_invariant_case_coverage.py`,
  `tools/test_invariant_deterministic_semantics.py`,
  `tools/test_test_audit.py`, `tools/test_invariant_pytest_static.py`
  expanded with regression cases for the fixes.

### Verification evidence
- `tools/run_tasks.py invariants`: **238 passed**.
- `tools/test_harness_purity.py` + `tools/test_harness_generality.py` +
  `tools/test_onboarding_docs.py`: **14 passed**.
- `tools/test_design_heldout_bench.py`: **22 passed**.
- `buildchain/verify_public_validation_false_flags.py`: **69 probes,
  0 remaining false positives**.

### Residual / follow-up
- Full H1-H24 sweep re-validation still pending after this cleanup (the
  in-flight sweep cannot represent these module edits reliably).
- Deeper prose semantification (loops/control-flow in `public_rules`,
  project/conftest fixture discovery, full state simulator) remains future
  work; current behavior is fail-safe/skip on ambiguity.
- `audit_leakage` still has a rare benchmark false-positive when an
  independently generated test function name collides with a hidden gold
  function name; this is benchmark-side, not core harness leakage.

## 9. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Removing fixture-shaped heuristics drops useful coverage/obligations | Migrate the underlying generic constraint semantics into the structured model; test with neutral contracts before deleting old branches; keep warnings during transition. |
| Structured parser misses unusual prose | Evidence/confidence tags; skip/warn on ambiguity rather than guess; fail-open for unknown phrasing. |
| New purity tests over-block legitimate words | Load exact fixture tokens/clause alternatives; allow generic English words; maintain explicit allowlist only for neutral synthetic docs/tests. |
| Audit changes weaken guard safety | Keep fail-closed guard; preserve positive controls for unauthorized raises/removals; add negative tests for dropped tests and rejected retries. |
| Shared parser refactor causes broad regressions | Incremental migration per module with regression tests, then full CPU suite + sweep before deleting legacy code. |
| Source mutation smoke slows CPU tests | Keep opt-in/default off; cap mutants; batch with reference baseline; keep non-blind gate. |
| Existing tests encode fixture-shaped assumptions | Rewrite them with neutral synthetic contracts and add explicit anti-overfit assertions; update plan evidence after changes. |
