# Blind Invariant Evaluation Implementation Plan

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

Date: 2026-12-26
Scope: `Z:\ivy-harness\research\bench\whack-arch`

## Implementation status (2026-12-26)

Implemented: blind/test_aware evaluation modes and CLI/env/report metadata;
blind planner workspace/task/prompt isolation (visible probes evaluation-only);
one-shot `generate_once` invariant generation in an empty blind workspace with
no baseline-failure repair/feedback or salvage; blind clarification-stop
downstream skip; blind leakage audit covering visible probes; targeted
requirement-ID contract-ref diagnostics; per-mutant execution diagnostics;
`safe` contract prompt guidance for unmentioned exports; and regression tests
in `tools/test_blind_evaluation.py`. CPU blind selftest is 24/24 strict 1.0.

Deferred/partial from this plan: automatic contract-derived obligation
derivation for every default/keyword-only/returns field across arbitrary
contracts (fixtures still carry explicit structured obligations/clauses), and
a deeper public-evidence-only export-surface validator for production contracts.
The comparison live run is recorded at the end of implementation.

## Invariant-generator grounding, sizing and conformance implementation (2026-12-28)

Implemented the plan in `docs/plans/INVARIANT_GENERATOR_IMPROVEMENT_PLAN.md`:
source-blind prompt mode (fix 1), deterministic public-contract API cards
(fix 2), statement-only clause/obligation cards with stable IDs (fix 4),
obligation-driven test sizing with explicit AST deduplication and
parameterized/looped consolidation checks (fix 5), a spec-only pre-freeze
contract-conformance gate with fail-closed diagnostics (fix 3), baseline vs
mutation/conformance reporting fields (fix 6), and regression controls (fix 7).
No fixed per-invariant test cap or silent truncation is used.

Blind feature switches are controlled by
`DESIGN_HELDOUT_INVARIANT_FEATURES` / live-runner `--features` (`all`, `none`,
or a comma list of `prompt`, `card`, `obligations`, `conformance`, `sizing`,
with `fix1`..`fix5` aliases); each case report records the resolved map under
`invariant_features`. Legacy `test_aware`/production defaults are unchanged.

Blind static-diagnostic recovery is separately controlled by
`DESIGN_HELDOUT_INVARIANT_RECOVERY` / `--invariant-recovery` (`none` default,
`static`): bounded recovery turns use only public contract/invariant/code
diagnostics (AST guards, sizing/row-shape and conformance gates), never source,
gold data, baseline tails, mutants, or evaluation results; `salvaged_tests`
stays 0 and `generation_feedback_used` stays false. Exhaustion fails closed as
`invariant_static_recovery_exhausted`; reports record per-attempt diagnostics
and summary `static_recovery_*` fields. Live recovery check (`job-02d7a8f1`,
3 cases): 1/3 strict pass; H14 malformed parametrize rows were caught
pre-freeze but not repaired after two static turns (fail-closed exhaustion);
H2 semantic assertion errors had no static diagnostic; H1 required no recovery.

Follow-up hardening added `--static-recovery-rounds`,
`--evaluate-exhausted-recovery` / `DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY`
(diagnostic-only evaluation: never counts as pass, no model feedback), richer
pytest/runtime/test-quality/protocol/public-rule static validation, structured
parametrize rendering, patch-only/fresh-fallback recovery, collection-vs-import
failure taxonomy, and generic rubric semantic expansion. Latest live hardening
A/B: full 3-case one-shot 1/3 vs recovery 0/3 (`job-731cfbb2`, diagnostic-only
evaluation 2); focused H2 rerun after formula/path fixes one-shot 0/1 vs
recovery 1/1 strict (`job-c74daa57`, public contract formula caught wrong
expectations and patch/fresh recovery fixed them). Frozen public rule metadata
added and freeze manifest updated.

## Objective

Make the scored held-out design evaluation **test-blind**:

- invariants and model-generated tests must not see visible probes, generated
  tests, gold tests, gold source, gold mutants, or evaluation results;
- once generated, invariants/tests are frozen and evaluated against the
  held-out implementation and mutants **without feedback** to the model;
- tests and probes are only evaluation instruments, never authoring hints.

Public specifications, requirements, and the planner-created public API
contract remain allowed inputs. Answer oracles remain separate clarification
inputs and must never be folded into the public spec.

## Current leakage / feedback points to remove from scored runs

1. `design_heldout_bench.materialise_planner` writes visible probe test files
   into the planner workspace, and `public_task` exposes `visible_test_paths`.
2. `harness/design/stage.py` includes visible test source/names in D1,
   D1C, D2, alignment, and supervisor prompts (`_visible_source`,
   `visible_test_names`), and validates visible-test coverage in `design_check`.
3. `design_heldout_bench.run_case` calls `invariant_tests.generate_validated`
   against the held-out implementation with `repair_rounds`/`repair_partial=True`;
   baseline failures from the held-out implementation are fed back as repair
   prompts, and failing tests can be salvaged away.
4. `invariant_tests.normalize_test_imports` reads target source symbols from the
   workspace during generation; when given the held-out implementation that is
   an implementation oracle, not just a mechanical import fix.
5. The benchmark invariant prompt currently omits visible probes, but tests are
   still exposed through planner inputs, repair feedback, and workspace content.
   This must be enforced by construction and regression tests, not convention.
6. The planner contract/invariants can indirectly encode visible-test behavior
   because planner prompts include visible tests.

## Evaluation boundary matrix

| Artifact | Blind authoring phase | Evaluation phase |
|---|---|---|
| Public spec lines | Allowed prompt input | Allowed reference |
| Requirements / planner contract / invariants | Allowed | Allowed |
| Clarification answer oracle | Only requested answers | Allowed for reporting |
| Visible probes | **Forbidden to model** | Evaluation-only fixture asset |
| Held-out gold source | **Forbidden** | Allowed for execution/mutation only |
| Held-out gold tests / mutants | **Forbidden** | Evaluation-only; never feedback |
| Generated tests/invariants | Frozen output | Evaluated; no repair feedback |
| Baseline/coverage/mutation results | **Forbidden to model** | Grading/report only |

## Mode and configuration design

Add a generic mode flag with explicit reporting, preserving existing schemas and
compatibility facades:

- `evaluation_mode`: `"blind"` (new default for scored held-out benchmark
  sweeps) or `"test_aware"` (legacy/debug mode for comparison only).
- CLI flags: `--blind-eval` / `--test-aware` on `design_heldout_bench.py` and
  `design_heldout_live_run.py`; env override e.g.
  `DESIGN_HELDOUT_EVALUATION_MODE=blind|test_aware`.
- Report `evaluation_mode` and `oracle_feedback_used` / `repair_rounds_used`
  fields. Keep existing result keys and summaries intact.
- Production `run_design_stage` keeps existing behavior by default; add a
  task/policy flag (e.g. `task["test_blind"] = True`) used by the benchmark and
  available to callers that want the same test-blind contract.
- In blind mode force held-out repair disabled
  (`DESIGN_HELDOUT_REPAIR_ROUNDS` ignored / treated as 0; no partial salvage).

## Phased implementation

### Phase 0 — Policy, fixtures contract, and report metadata

1. Add `evaluation_mode` policy helper (e.g. in `buildchain/design_heldout_bench.py`
   or a small shared module) with validation and CLI/env parsing.
2. Document that visible probes, gold tests, mutants, and source are
   evaluation-only assets under blind mode.
3. Add report metadata:
   - `evaluation_mode`;
   - `planner_workspace_has_tests` (must be false in blind mode);
   - `generation_feedback_used` (must be false);
   - `salvaged_tests` (must be 0/absent in blind mode);
   - `prompt_audit` results for heldout test/source leakage.
4. Keep `test_aware` mode behind an explicit flag for legacy comparison and
   existing regression preservation.

### Phase 1 — Planner and invariant authoring test-blind isolation

1. Add `public_task(case, *, include_visible_tests=False)` (or mode-aware
   `public_task`) so blind task payload has `spec`, `title`, `required_files`
   and no visible test paths/content.
2. Update `materialise_planner`:
   - blind mode writes **no** visible probe files into planner workspace;
   - test-aware mode keeps current behavior;
   - add a guard/assertion that the planner workspace contains no test files in
     blind mode.
3. Update `harness/design/stage.py` to support `task["test_blind"]`:
   - `_visible_source` returns `""` when blind (never read test files);
   - D1 requirement sources must be `spec:<n>` only; `_source_problem` knows
     visible names are empty;
   - D1/D1C/D2/alignment/supervisor prompts omit visible-test sections/names
     when blind; keep current prompts unchanged for non-blind tasks;
   - `design_check` skips visible-test coverage checks when no visible tests
     are presented;
   - no prompt text includes `test:<name>` examples of hidden tests.
4. Update prompt wording conditionally or via generic spec-only templates so the
   model is not told to inspect visible tests it cannot see.
5. Keep `reference_design`/`make_fake_planner` selftests mode-aware: reference
   requirements cite spec lines only in blind mode; reference test covers use
   contract targets, not visible test names. Legacy test-aware fixtures remain
   covered by the old tests.
6. Add prompt-sink assertions: no visible/gold test names, code, source
   snippets, or mutant descriptions appear in planner or invariant prompts.

### Phase 2 — One-shot generation and evaluation-only execution

1. Split `design_heldout_bench.run_case` into two explicit phases:
   - **Authoring/freeze phase:** call `invariant_tests.generate_tests` (or a
     new `generate_once` wrapper) with a sanitized public workspace containing
     only public task files/stubs, never held-out gold source; no baseline run,
     no repair call, no salvage, no mutation oracle. Freeze parsed tests,
     calls/timings, and static AST/guard results.
   - **Evaluation phase:** copy frozen generated tests into the evaluation
     workspace containing held-out implementation and mutants; run baseline,
     coverage, mutation validation, flakiness checks, and grading.
2. Disable oracle feedback in blind mode:
   - `repair_rounds=0`, `repair_partial=False`; no baseline failure tails or
     target-source lines returned to the model;
   - keep only model-output-internal checks before freeze: JSON parse/shape,
     syntax/AST guards, banned imports/tautology guards; no held-out
     implementation execution;
   - preserve optional shape-only retries (if kept) and record them separately
     as decode attempts, not oracle repair.
3. Do not use `normalize_test_imports` against held-out source in the blind
   generation phase:
   - either normalize from the public contract's exact module/symbol names, or
     move mechanical import normalization to the evaluation phase before
     baseline execution;
   - add regression test that a hidden-only public symbol from gold source
     cannot influence generated prompt/test normalization.
4. Ensure `generate_validated` is not used in blind mode unless a new
   `oracle_feedback=False` path is added; if retained for legacy mode, its
   behavior stays unchanged for `test_aware`.
5. Enforce clarification stop as terminal in blind mode (skip invariant
   generation/evaluation unless explicitly requested for diagnostics).

### Phase 3 — Spec/contract-derived obligations (no test leakage)

1. Derive structured obligations from public spec/requirements and normalized
   planner contract only:
   - parameter defaults and keyword-only markers;
   - raises/exception paths;
   - constants/exact values/returns;
   - protocol methods and dependency injection/config requirements;
   - state/immutability clauses.
2. Map obligations to invariants/tests deterministically and report gaps
   (targets H17-style omitted default and H15-style wrong `contract_refs`).
3. Validate invariant refs against contract symbols; reject requirement IDs with
   targeted repair diagnostics/hints derived only from contract metadata.
4. Add export-surface check using only public evidence (spec/requirements/
   invariants/visible? **not** visible tests in blind mode): flag exports not
   supported by the public spec/invariant surface; do not compare to hidden gold
   contract for model guidance.
5. Keep obligation checks in production `contract_check` reusable and test
   parity between production and benchmark grading.

### Phase 4 — Diagnostics, hygiene, and controls

1. Persist grading-only per-mutant outcomes and missed descriptions in report
   artifacts; separate strict (`1.0`) from non-strict threshold outcomes.
2. Extend prompt leakage/hygiene gates for blind mode:
   - include visible probe test names/code fragments, generated test names,
     gold source symbols, gold test names, mutants, and answer-oracle phrases
     in the forbidden prompt vocabulary;
   - run `audit_leakage` against the full prompt sink and assert zero hits;
   - fail closed if blind planner workspace contains test files or prompt text
     contains any test/source oracle marker.
3. Keep authoring-time paraphrase/ambiguity controls offline:
   - do not feed controls or answer oracles into planner/generator prompts;
   - validate public spec ambiguity before freeze; clarify specs or oracle
     entries rather than adding test hints.
4. Add report fields for per-invariant generation state:
   `n_tests`, `parse_error`, `guard_errors`, `all_tests_failed_baseline`,
   `all_invariants_tested`; never silently hide zero-test invariants behind
   salvage.

### Phase 5 — Regression tests and live comparison

Add CPU tests covering:
1. `materialise_planner` blind workspace has zero test files; test-aware
   workspace still materializes visible probes (legacy compatibility test
   preserved).
2. Planner prompt sink in blind mode contains no visible/gold test names or
   code, no `test:<name>` requirement source, and no gold source/mutant text.
3. Invariant prompt in blind mode contains contract+invariant only; no visible
   probes, gold source, gold tests, or mutant descriptions.
4. One-shot evaluation: fake chat that returns a test failing baseline or
   contradicting the contract is not repaired and not retried with heldout
   implementation feedback (`chat` call count fixed; no baseline tail in any
   prompt); result records failure and `salvaged_tests=0`.
5. Clarification stop skips invariant generation/evaluation in blind mode.
6. Contract-derived obligation catches omitted default parameter coverage and
   rejects requirement-ID `contract_refs`.
7. Extra-export/API-surface validation uses public spec evidence only and does
   not leak hidden gold names.
8. Per-mutant diagnostics persist missed mutant details only in grading reports.
9. Existing selftests remain green in `test_aware` mode; new reference tests
   pass in blind mode with spec-only requirements/contract fixtures.
10. H22/H16-style cases remain honest failures (not auto-corrected by visible
    probe or baseline feedback) and H17/H15 validator gaps are reported clearly.

Then run:
- `tools/run_cpu_checks.py`, purity, quality ratchet, `task_lint.py`;
- full held-out CPU selftest in both modes;
- full live H1–H24 blind sweep through gpuq with no fail-fast, compared against
  the legacy `test_aware` baseline (reporting outcomes, not tuning fixtures to
  raise pass rate).

## Compatibility and rollout

- Preserve all existing CLI/env/result keys and compatibility facades.
- Default existing production design workflows to current behavior unless
  `test_blind` is explicitly set; make scored held-out sweeps default to
  `blind`.
- Keep `test_aware` mode available only as explicit opt-in diagnostic/legacy
  mode; label reports clearly so test-aware passes are never presented as blind
  efficacy results.
- Update `docs/DESIGN_CONTRACT_CODESIGN.md`,
  `docs/plans/NON_GENERIC_REMEDIATION_REPORT.md`, and `docs/HARNESS_MISTAKES.md`
  after implementation.

## Risks and guardrails

- Expect lower pass rates in blind mode; do not weaken grading or add visible
  test hints in response.
- Planner contract ambiguity may increase clarification stops; treat as valid
  outcome.
- `reference_design`/selftest fixtures that depend on visible-test requirement
  coverage must be made mode-aware without deleting legacy tests.
- Mechanical import normalization or any post-generation execution must not
  leak hidden source symbols back to the model.
- Never expose held-out mutants, gold source/tests, baseline outputs, or
  answer-oracle content in any blind prompt or repair message.

## Paired live comparison (2026-12-26)

Both sweeps used the same 12-case subset (`H13`–`H24`) with current corrected
fixtures, `--no-fail-fast`, and the same live model server:

- Blind: `buildchain/design_heldout_runs/live-compare-blind-h13-h24.json`
  (`gpuq` `job-86666564`)
- Test-aware: `buildchain/design_heldout_runs/live-compare-test-aware-h13-h24.json`
  (`gpuq` `job-6c1c591d`)

### Summary metrics

| Metric | Blind | Test-aware |
|---|---:|---:|
| Cases | 12 | 12 |
| Passed | 2 | 4 |
| Strict passes | 1 | 2 |
| Non-strict passes | 1 | 2 |
| Clarification stops/notes | 5 | 4 |
| Unexpected failures | 5 | 4 |
| Contract OK | 10 | 10 |
| Invariants OK | 5 | 6 |
| Mean contract score | 0.971 | 0.986 |
| Mean invariant clause ratio | 0.848 | 0.879 |
| Baseline OK | 2 | 12 |
| Execution enforced | 2 | 10 |
| Execution strict | 4 | 6 |
| Mean mutation score | 0.953 | 0.975 |
| Generation feedback used | 0/12 | 12/12 |
| Planner workspace has tests | 0/12 | 12/12 |
| Salvaged tests (total) | 0 | 11 |
| Leakage audit clean | 12/12 | 12/12 |

Blind mode verified isolation on every case: `evaluation_mode=blind`,
`planner_workspace_has_tests=false`, `generation_feedback_used=false`,
`salvaged_tests=0`, and clean leakage audits. All 5 blind clarification stops
skipped downstream execution (`clarification_downstream_skipped=true`). In
test-aware mode all cases used visible probes and generation feedback; 7 cases
salvaged 11 generated tests from baseline feedback.

### Per-case outcomes

| Case | Blind | Test-aware | Key signal |
|---|---|---|---|
| H13 parking_lot | clarification stop | pass non-strict 0.944 | Test-aware planner satisfied; blind stop skipped downstream |
| H14 ledger_totals | fail | clarification stop | Blind: contract/inv 1.0, mutation 1.0 strict, but baseline false from unrepaired model test bugs. Test-aware: mutation 1.0 strict, inv 0.833, baseline true, 1 salvaged; planner ended clarification stop |
| H15 parse_version | pass strict 1.0 | clarification stop | Blind strict pass; test-aware planner stop with execution still run (legacy mode) |
| H16 to_base | fail | fail | Both inv 0.714; test-aware repaired baseline (1 salvaged) and execution OK, still fails invariant clause gate |
| H17 shopping_cart | pass non-strict 0.864 | fail | Blind passes; test-aware inv 0.875 missed `remove` default mutation (mutation 0.955) |
| H18 sched_time_slots | fail | fail | Blind inv 0.857, mutation 0.857, baseline false; test-aware contract 0.944, mutation 0.952, baseline true |
| H19 topological_order | fail | fail | Blind contract 0.778 / inv 0.714; test-aware contract 0.889 / inv 0.857; both mutation 0.95 |
| H20 parse_cents | clarification stop | pass strict 1.0 | Blind stop skipped downstream; test-aware strict pass with 1 salvaged |
| H21 logbook | clarification stop | pass strict 1.0 | Blind stop skipped downstream; test-aware strict pass |
| H22 tokenpkg | clarification stop | clarification stop | Blind skipped downstream; test-aware legacy mode ran downstream (inv 0.6, mutation 0.95, 4 salvaged) |
| H23 parse_date | clarification stop | pass non-strict 0.952 | Blind stop (contract 0.875, inv 0.4); test-aware pass |
| H24 fnv1a32 | fail | clarification stop | Blind mutation 1.0 strict but baseline false from model test bug (positional-only assumption); test-aware baseline true with inv 0.667, planner ended clarification stop |

### Findings

- The two modes produce different planner outcomes on several cases (e.g.
  H13/H20/H21/H23 stop in blind but satisfy in test-aware; H14/H15/H24 satisfy
  in blind but stop in test-aware), so single-run pass counts are confounded by
  planner sampling variance. Blind passes are reported separately and the
  fixtures were not tuned to raise the blind pass rate.
- Test-aware repair removed baseline failures observed in blind mode on
  H14/H16/H18/H19/H24 and salvaged 11 tests overall, demonstrating that the
  legacy mode's generation feedback materially changes evaluation outcomes.
- Blind failures are genuine model-side test/spec errors left unrepaired by
  design (e.g. wrong argument shapes in H14, bool-subclass assumption in H18,
  wrong topological orders in H19, positional-only assumption in H24), which is
  the behavior the blind benchmark is intended to measure.
- No harness bug was surfaced by the paired sweeps; implementation and
  regression tests remain unchanged after the comparison.
