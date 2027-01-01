> **Onboarding/rules:** start with `docs/ONBOARDING.md`, `AGENTS.md` and
> `docs/CODE_QUALITY.md` (canonical rules); this page is an implementation plan and
> evidence note, not onboarding or operating rules.

# Invariant Generator Generality Remediation Plan

Date: 2026-12-31  
Repo: `Z:\ivy-harness\research\bench\whack-arch`  
Related audit: `docs/plans/INVARIANT_GENERATOR_GENERALITY_AUDIT.md`  
Baseline acceptance evidence: `full-suite-generality42-20261231` (`job-25c24cf5`):
22/24 pass, 18/24 strict, 22/24 baseline_ok, 0 early aborts, 0 audit-introduced
baseline failures, 0 leakage.

## 1. Goal

Remove held-out-shaped prose triggers, hardcoded semantic algorithms, and
fixture-shaped prompt/test patterns from the invariant generator while
preserving the current success rate.

Success is defined as no regression from the sweep42 baseline on fresh frozen
H1–H24 validation:

- pass >= 22/24 (hard acceptance remains >= 20/24);
- strict >= 18/24;
- early_abort = 0;
- audit_introduced_baseline_failures = 0;
- leakage failures = 0/24;
- 69-probe public false-positive audit = 69/0;
- `tools/run_cpu_checks.py --with-invariants` green;
- quality ratchet green;
- no held-out IDs/package/symbol names/task-shaped prose rules in `harness/`.

The plan must not trade one set of task-shaped heuristics for another. The
replacement must be generic contract semantics plus generic advice.

## 2. Core design principle

Split the system into three layers:

1. **Task data** (`buildchain/design_heldout_*`):
   - Public prose/spec/contract data.
   - Optional structured public semantics that restate what the public contract
     already says (no hidden tests, gold code, mutants, or evaluation results).
2. **Generic semantics/validation engine** (`harness/`):
   - Consumes structured public semantics and generic AST/contract structures.
   - Contains no task IDs, fixture nouns, exact held-out contract sentences, or
     algorithms keyed to one fixture's formula.
3. **Generic authoring advice** (`harness/invariant/prompts.py`):
   - States how to derive tests from any stated rule.
   - Does not enumerate held-out archetypes.

The migration rule is: **the generator may know public rules; the harness may
not know held-out facts or phrasing.**

## 3. Finding-to-remediation map

| Audit finding | Current task-tailored mechanism | Replacement | Success-preservation mechanism |
|---|---|---|---|
| H1 | Exact English regexes for `first len(items) % groups ...` and `retries + 1 attempts`, plus hardcoded partition algorithm | Declarative public rules on the contract (partition distribution, attempt budget) evaluated by a generic rule evaluator | Encode only what contract prose already states; keep identical validator diagnostics during migration; differential replay on all sweep42 accepted tests; selected live validation for affected cases |
| H2 | H16 alphabet, H20 optional prefix, H22 separator, H19 pair-skip heuristics derived from fixture prose | Structured public rule metadata for affixes, token/separator policy, output alphabet/range mapping, pair/container relations; obligations/checks derive from fields | Preserve obligation requirement text/severity initially; compare derived obligations for all 24 fixtures old-vs-new; verify no accepted test becomes newly blocked |
| H3 | Long held-out-shaped scenario checklist in blind prompt | Generic contract-derived instructions + rule-class hints generated from structured rules (e.g. optional affix → omitted/present/invalid; numeric bound → below/at/above) | A/B selected runs for affected categories; prompt token count not larger; full frozen sweep gate |
| H4 | Fail-open `_RAISES_DOMAIN_SKIP_WORDS` keyword blocklist | Structural checkability from parsed constraints/structured rules + explicit unsupported-diagnostic path | Replay sweep42 public validation on all audited tests and probes; false-positive audit 69/0; only block when all relevant constraints are modeled |
| H5 | Derived-prompt marker exemption in `audit_leakage` | Scan full model-visible prompt after subtracting only exact generated-test payload strings/names; no blanket marker filter | Run leakage audit over sweep42 artifacts under new rule; update regression to accept only model-authored names; require 0 leakage |
| H6 | Fixture-mirroring “neutral” tests; renamed family gaps | Move fixture-specific regressions to buildchain; keep neutral paraphrase/invariance tests in `tools/`; add family-agnostic assertions | All existing bug/probe controls retained; new paraphrase matrix ensures rules generalize or fail closed |
| M1 | Leading-zero `integer part` / `fraction` hardcoded tokens; scope extractor often empty | Structured component grammar for numeric/delimited values; generic component splitter driven by declared separators/affixes | Differential obligations and coverage checks on H15/H20 and neutral decimal/version fixtures |
| M2 | Hand-picked type-only rejection word allowlist | Structured rejection clause parsing / predicate classification; conservative fallback for unparsed clauses | Replay all sweep42 tests and existing validator tests; equivalent-paraphrase fixtures |
| M3 | Failure-shaped audit precheck rules; formula-only additive rows | Generic additive-row verifier over structured formula/examples; structured arity/raise authority checks | Replay saved audit candidates/metadata from recent sweeps; run audit-heavy selected cases; preserve guard precheck tests |
| M4 | “blind” full-suite run uses fake planner with reference contract/invariants | Add explicit additive metadata/label for fake-planner reference mode; separate true live blind-planner path | No change to generated prompts or evaluation results; schema backward-compatible; report/tests clarify mode |
| M5 | Rubric synonym tables and static-recovery downgrade keyed to rule names | Move synonym equivalences into fixture clause/obligation data; emit structured diagnostic severity (`coverage` vs `correctness`) and gate fallback on severity | Differential grading on saved sweep42 reports must reproduce pass/strict/baseline scores exactly |
| M6 | Fixture prose edits toggle harness control flow | Move semantic triggers to structured fields; prose is presentation-only for harness logic | Paraphrase test: same structured rule with different prose produces identical prompt/validation behavior |

## 4. Phased implementation

### Phase 0 — Baseline capture and differential harness

Purpose: make “do not lose success rate” measurable before changing behavior.

1. Freeze sweep42 artifacts as the reference corpus:
   - contracts, invariants, generated/audited tests, reports, summaries;
   - selected runs 34–38 for regression snapshots.
2. Add a **shadow differential replay tool** (buildchain or tools, CPU-only):
   - load every case contract/invariant and all saved generated/audited tests;
   - run old vs new:
     - derived case obligations,
     - public validation blockers/warnings,
     - coverage diagnostics,
     - partition/attempt/prefix/separator/leading-zero/shape checks;
   - report any new blocker on a sweep42-baseline-passing test, any
     disappeared blocker on a rejected candidate, or changed obligation family;
   - compare grading on saved reports for scoring changes.
3. Add snapshot tests for the current diagnostic strings and obligation
   families. Migration should preserve messages where recovery/audit behavior
   depends on them.
4. Add a mode label in benchmark metadata for “fake planner / reference
   contract” without changing existing result keys.

Exit gate:

- differential tool reproduces current sweep42 results deterministically;
- CPU tests cover old-vs-new comparison harness.

### Phase 1 — Fix leakage audit without changing generation behavior

1. Replace `_DERIVED_PROMPT_MARKERS` blanket filtering with payload-aware
   scanning:
   - compute allowed strings/names from the model-authored generated test
     payload;
   - scan all model-visible prompts; allow only names/code that appear in that
     payload; reject any other hidden gold/visible test name.
2. Update `tools/test_blind_evaluation.py`:
   - hidden gold test name in an audit prompt must be rejected;
   - a model-authored generated test name may appear in follow-up audit text.
3. Scan sweep42 saved prompts/artifacts under the new leakage rule.

Exit gate:

- sweep42 leakage remains 0/24;
- new positive leakage regression fails on old behavior and passes after fix.

### Phase 2 — Introduce declarative public semantics and migrate formula/prose rules

1. Add an optional, additive `contract["semantic_rules"]` (or `rules`) schema
   in buildchain fixture contracts. Initial rule kinds:
   - `balanced_partition`: items param, groups param, remainder-first
     distribution;
   - `attempt_budget`: retry param, default, `retries + 1` limit;
   - `optional_affix`: prefix/suffix literal and placement;
   - `character_region`: token char class + separator policy;
   - `output_alphabet`: value range → character range;
   - `numeric_component_rules`: component split/leading-zero/non-empty rules;
   - `pair_relation`: element types/cross-field reference constraints.
2. Implement a generic rule interpreter in harness that consumes only these
   structured fields:
   - do not match exact fixture sentences;
   - validate rule schema strictly;
   - support generic expression forms for arithmetic limits/distributions
     rather than one hardcoded formula.
3. Encode in fixture contracts only semantics already present in public prose:
   - H11 partition rule;
   - H4 retry/attempt rule;
   - H16 output alphabet range;
   - H20 optional `$` affix;
   - H22 token/separator policy;
   - H15/H20 leading-zero/components;
   - H17/H19 relation/container constraints where generic schema needs help.
   Do **not** encode hidden mutant descriptions, gold tests, gold source, or
   evaluation feedback.
4. Current prose branches remain temporarily while shadow comparison proves
   parity. For each migrated rule:
   - run old prose path and structured path in shadow;
   - require identical obligations/blockers/families/messages on all 24 cases;
   - compare parameters/rows from curated neutral paraphrase fixtures;
   - remove the prose branch only after parity.
5. Add fixture validation:
   - every structured rule must correspond to a public prose statement;
   - rule data must not contain hidden vocabulary/mutants/gold;
   - generic fallback for contracts without semantic rules is conservative/fail
     closed.

Exit gate:

- all sweep42 accepted/audited tests have identical validation outcome under
  new structured path;
- removed prose rules are absent from harness source (behavioral paraphrase
  tests pass);
- CPU tests include neutral, renamed-identifier/synonym fixtures;
- selected runs for H4/H11/H15/H16/H19/H20/H22 show no pass/strict regression
  before full sweep.

### Phase 3 — Replace the blind prompt checklist with generic rule-derived advice

1. Remove the long held-out-shaped enumeration in `prompts.py` (prefixes,
   zero-fill, clamp/cycle, status classes, fractional inputs, mixed case,
   stateful duplicate/non-first removal, snapshot copy wording).
2. Generate generic advice from structured rules/constraints:
   - universal core:
     - cover every stated rule and public symbol;
     - isolate one rule per negative row;
     - keep other inputs valid;
     - derive expected values with a reference helper from the stated rule;
     - respect defaults and do not add unstated behavior.
   - rule-derived optional lines:
     - optional affix → omitted/present/repeated/misplaced tests;
     - numeric range → below/at/above boundary tests;
     - enum/set → member/non-member boundary tests;
     - iterative/order/state rule → step-by-step reference helper and state
       isolation tests;
     - snapshot/copy rule → independent snapshot before mutation.
   The generic rule-class wording is driven by structured fields, not matching
   fixture nouns or task IDs.
3. Keep prompt length equal or smaller; ensure public contract JSON/card
   already carries the same public semantic rules.
4. Validation:
   - selected A/B runs for representative categories (numeric/formula,
     string grammar, container/state, ordering/state);
   - compare pass/strict/audit behavior;
   - run two seeds or two full sweeps and require no loss against sweep42.

Exit gate:

- no task-shaped checklist in `prompts.py`;
- affected selected cases at least match baseline pass/strict;
- full frozen sweep meets baseline pass/strict/early/audit/leakage gates.

### Phase 4 — Replace remaining fixture-shaped heuristics

1. **Fail-open skip list (`deterministic_semantics.py`)**:
   - delete `_RAISES_DOMAIN_SKIP_WORDS` role as a dialog switch;
   - decide checkability from parsed constraints/semantic rules;
   - if unsupported, emit explicit warning/diagnostic, not silent skip;
   - replay all 69 false-positive probes and sweep42 tests to avoid new false
     blocking of valid generated tests.
2. **Type-only rejection parsing (`public_contract_checks.py`)**:
   - structured predicate classification for wrong-type/empty/length/charset;
   - support paraphrases (“either argument is not a string”);
   - keep conservative skip for unparsed clauses.
3. **Leading-zero/component parser (`constraint_model.py`, `case_coverage.py`)**:
   - use structured grammar/separators; remove `integer/fraction/whole` token
     special cases from generic code;
   - add neutral tests for colon/slash/currency-style components.
4. **Pair/graph carve-out (`case_obligations.py`)**:
   - replace `known|self-edges|distinct|unique` keyword suppression with
     structured cross-field relation (`references`/`unique`/`no-self`) and skip
     only the conflicting standalone element-type obligation generically.
5. **Output-alphabet validation (`public_family_checks.py`)**:
   - validate output semantics/assertions rather than raw substring presence;
   - ensure both parametrize-expected and direct-assertion forms work.
6. **Generic matrix/row coverage**:
   - keep schema-driven row/container checks; remove any single-fixture
     “string row only” special casing by requiring an invalid row of the
     declared wrong type via schema (accept any equivalent invalid row shape;
     tests use neutral examples).

Exit gate:

- all remaining exact-phrase branches removed or reduced to broad syntactic
  parsing that passes paraphrase tests;
- differential replay and 69-probe audit clean;
- CPU gates green.

### Phase 5 — Clean audit/orchestration/test surfaces and documentation

1. **Audit precheck/retry (`harness/design/test_audit.py`)**:
   - evaluate additive parametrize rows against structured public
     formula/examples generically;
   - replace wrong-arity-lambda special case with generic
     arity/raise-authority predicate validation;
   - retain quote/derivation/weakening guards and positive controls.
2. **Benchmark-local rubric synonyms / recovery downgrade**:
   - move synonym equivalences into fixture clauses/obligation aliases;
   - emit structured diagnostic severity from validators; gate recovery
     downgrade on severity/category, not exact rule-name set.
   - differential scoring on sweep42 reports must reproduce same scores.
3. **Fake-planner reporting**:
   - add explicit additive metadata/label (`planner_mode="fake_reference"` or
     equivalent) and update docs/tests;
   - keep separate true live-planner path; do not break existing schemas.
4. **Tests cleanup**:
   - move fixture-specific held-out regression tests under buildchain/;
   - keep neutral `pkg.mod` tests in `tools/` and add paraphrase invariance
     tests for each parser/rule;
   - extend `BLIND_PROMPT_MODULES` to all diagnostic/recovery modules whose
     strings can reach model-visible prompts;
   - add a behavioral test that checks no held-out-specific obligation family
     is derived from neutral prose.
5. **Docs**:
   - update `docs/HARNESS_DECOUPLING.md`, `docs/HARNESS_MISTAKES.md`, audit report, and
     remediation plan status;
   - record that token-level purity is necessary but insufficient.

Exit gate:

- no fixture-mirroring tests in maintained generic `tools/` suites except
  explicitly marked end-to-end benchmark tests;
- CPU checks, purity/generality/oracle hygiene/leakage tests all green.

## 5. Success-rate preservation strategy

Because generation is stochastic, “no loss” must be measured both offline and
live:

1. **Offline replay first**:
   - All sweep42 generated/audited tests must get the same acceptance outcome
     through the new validators (or changes must be proven bug fixes matching
     old intended behavior, not accidental new blockers).
   - All saved audit patches/candidates should be replayed through precheck
     logic to confirm guard decisions remain stable.
   - All saved report scoring should remain identical under rubric/metadata
     refactors.
2. **Selected live regression before full sweep**:
   - affected cases per phase: H4/H11/H14/H15/H16/H19/H20/H22 for structured
     semantic rules; H1/H3/H5/H6/H8/H9/H13/H17/H18/H21/H23 for prompt/state
     advice; all audit-heavy cases for audit guard changes.
   - compare pass/strict/early_abort/audit-introduced against baseline.
3. **Frozen full-suite gate**:
   - run fresh full H1–H24 with both retry flags enabled;
   - require pass >= 22/24, strict >= 18/24, early_abort 0,
     audit_introduced_baseline_failures 0, leakage 0;
   - require a second consecutive frozen full sweep with pass >= 20 and strict
     >= 18, and aggregate pass/strict not below sweep42, to distinguish true
     preservation from single-run variance.
4. **Regression budget**:
   - any previously passing baseline case that drops must be analyzed;
   - a drop caused by a new validator false positive is a blocker;
   - a drop caused solely by prompt stochastic variance must be rerun selected
     and then adjudicated by two-sweep aggregate, not silently accepted.

## 6. Guardrails / what not to do

- Do not add more fixture-prose regex branches to `harness/`.
- Do not add task IDs/package/symbol names to `harness/` or generic tests.
- Do not encode hidden mutants/gold tests/evaluation feedback into structured
  contract metadata or prompt cards.
- Do not keep old task-shaped paths hidden behind renamed generic families.
- Do not weaken assertions/security/leakage checks just to preserve scores.
- Do not call a reference-contract fake-planner run an end-to-end blind planner
  run without explicit labeling.
- Do not rely only on token denylist purity tests; add paraphrase/invariance
  behavior tests.

## 7. Suggested order and expected risk

1. Leakage audit fix (low risk, high integrity value).
2. Differential replay harness (no behavior change).
3. Structured semantic rules + migration of formula/obligation checks (medium
   risk; highest success sensitivity; do shadow parity first).
4. Prompt checklist generalization (medium risk from stochastic outputs; A/B
   selected then full sweeps).
5. Fail-open skip list / type / component / pair parsing (medium risk;
   false-positive audit + replay protects success).
6. Audit precheck/rubric/recovery/orchestration refactors (low–medium risk;
   differential replay protects scoring/audit behavior).
7. Tests cleanup/docs (low risk once behavior is proven).

This order removes the most task-shaped logic while continuously proving that
the sweep42 success rate is preserved rather than hoping a single final sweep
looks good.

## 8. Implementation status note (post-review correction)

Following review, all task-specific fixture edits and fixture-injected
semantic metadata were removed:

- reverted the H11 and H22 fixture prose wording changes;
- removed all `semantic_rules` blocks added to held-out case contracts;
- removed the fixture-rule metadata engine and its fixture-specific rule
  kinds/checkers from `harness/`;
- simplified the blind-generation prompt to generic rule-following advice
  without held-out-derived scenario categories;
- removed task-shaped case-family handlers and the H9-specific row-type
  requirement;
- deleted the sweep42 baseline snapshot/differential script that depended on
  behaviors being migrated away from.

Generalizable fixes retained include: payload-aware leakage scanning, generic
pure-evaluation/pure-assertion and mutation checks, generic contract/AST
conflict checks (empty-input policy, type-only rejection classification,
unverified exception-message matching, loop-unpack mismatches, local literal
shape checks), protocol-param ownership tightening, generic constraint parser
cleanup, unused-loop-target preprocessing, generic local-class attribute
guards for undefined instance/class/method attributes, and structured recovery
scoring with coverage-severity downgrade policy. Held-out cases remain
unmodified validation inputs.

Post-removal validation (`full-suite-generality46-20261231`, `job-7abd80b8`,
46m36s, unmodified held-out cases, generic-only code):

- 22/24 pass, 14/24 strict, 22/24 baseline_ok, 0 early aborts,
  0 audit-introduced baseline failures, 0 leakage failures.
- Failures: H4 and H19 generation-origin baseline semantic failures only.
- After adding the generic local-class attribute guard: CPU gates
  `run_cpu_checks.py --with-invariants` 1003 passed, 69-probe public
  false-positive audit 69/0, quality ratchet True. A scan of all generated and
  audited tests from sweep46 flags only the H4 missing-attribute tests; sweep44
  has zero local-attribute findings.
