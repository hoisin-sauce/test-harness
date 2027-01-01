# Contract + invariant co-design in the planning agent

> **Start here:** `docs/ONBOARDING.md`, `AGENTS.md`, and `docs/CODE_QUALITY.md` are the
> canonical onboarding and rules; use `docs/TASK_RUN_CLI.md` for task runs/restores.
> This subsystem note covers design-stage/contract code under root
> `harness/design/` and `tools/design_contract.py` (legacy facades preserved).
> Keep core logic generic, preserve CLI/env/result/schema contracts, add
> regression tests for every failure, don't add broad exception handlers
> (ratchet), and keep `tools/run_cpu_checks.py`, purity, ratchet, task lint,
> plus relevant audit/design/GUI suites green. Task data remains under
> `buildchain/longscope/<task>/`; use `gpuq` for live model runs.

Design mode now treats the public API contract and invariants as one paired
artifact before tests or code are generated:

1. **D1 requirements** (`REQ_SYS`) as before.
2. **D1C contract + invariants** (`CONTRACT_SYS`, prompt constants live in
   `tools/design.py`; stage execution in `harness/design/stage.py`): the
   model returns a lenient `api_contract` document and candidate `invariants`
   together. `tools/design_contract.py` normalises it into public exports with
   module, symbol, kind, signature, per-parameter purposes, return contract,
   raises, observable behavior, requirement links, and global
   dependency-injection / testability rules. Shared contract predicates
   (signatures, raises parsing, constants, testability, API surface, obligated
   facts, target validation) live in `harness/design/contract_eval.py`.
   Signatures encode parameter order, explicit defaults and keyword-only
   markers; class signatures describe constructor parameters.
3. **Deterministic co-design gate** (`design_contract.contract_check`, also
   called from `design.design_check`):
   - rejects missing/duplicate/invalid exports, invalid or incomplete
     signatures, missing parameter purposes, mismatched explicit defaults,
     missing return/raises/behavior contracts, constants without values,
     exceptions without semantics/bases, protocols without
     signatures/methods, and unknown exception names in `raises`;
   - requires global testability rules and injection/fake/offline wording when
     the contract surface includes external I/O, time or environment-dependent
     dependencies;
   - tolerates documented built-in exception descriptors as raises metadata,
     not module API surface, and validates malformed invariant targets;
   - requires every export to link to a requirement and every requirement to
     appear in the contract;
   - cross-audits invariants -> contract: explicit/derived contract references
     must exist, code-like API tokens in statements must be contract names, and
     every invariant must be observable through at least one designed test;
   - cross-audits contract -> tests/invariants: every test target must exist in
     the contract, and unused exports are flagged.
4. **Clarify or abstain**: explicit `open_questions` stop with
   `needs_clarification` before tests/code; deterministic gaps get a bounded
   contract repair loop (up to `max_rounds`) and then fail closed with
   `needs_contract_spec`, structured `contract_gaps`, and generated questions.
   `longscope_task` early-stops on both statuses, writes `<out>.questions.json`,
   and never runs phase/final gates or code.
5. **Freeze and generate**: D2 tests and D3 phases receive the binding API
   contract and invariant JSON in their prompts; `design_check` re-validates
   the final triple. Execution phases also receive the contract/invariants
   block (`longscope_twoagent.design_phase_text`).

## Standard test-environment answers file

Answered questions are persisted as a standard lookup file:

- `<task_dir>/answers.json`
- `<workspace>/tests/answers.json`
- plus the existing CLI/GUI sidecars (`--answers`, `<out>.answers.json`,
  `<out>.live_answers.json`)

The standard document is compatible with `design.load_clarifications` and adds
explicit lookup maps for the test environment:

```json
{
  "schema": "harness-clarifications-v1",
  "clarifications": [
    {"id": "Q1", "question": "Which exact default applies?", "answer": "300"}
  ],
  "lookup": {"Which exact default applies?": "300"},
  "by_id": {"Q1": "300"}
}
```

Lookup-only files (`{"lookup": {question: answer}}` or
`{"by_id": {id: answer}, "by_question": {question: answer}}`) are accepted when
loading; an optional `question_aliases` map expands explicit alias questions to
existing answers. `longscope_task` loads task-dir and workspace answers
automatically, persists supplied/live answers to both, forwards them to the
design stage and injects them as binding `RESOLVED CLARIFICATIONS` into every
later prompt; the question filter drops already-answered questions. The loader
also accepts a clarification-shaped `answer_key.json` if a task uses that
existing lookup convention.

## Held-out design benchmark

`buildchain/design_heldout_bench.py` + `buildchain/design_heldout_cases.py`
implement the held-out validation layer:

- public task = authoritative frozen spec lines + one minimal visible probe
  test; clarification answers live only in `design_heldout_answers/*.json` and
  are never folded into the public spec (`design_heldout_freeze.json` +
  `design_heldout_freeze.py` freeze artifact hashes and check separation);
- grading-only = held-out implementation source (`design_heldout_gold_data.py`,
  a data-only fixture module), gold tests and gold mutants;
- grading checks structured contract fields plus obligation facts/clauses
  (separate contract/invariant clauses; normalization, JSON set encodings,
  raises phrasings) and invariant obligations/targets/contract refs, then turns
  planner-created invariants into executable tests and runs them on the
  held-out implementation and mutants (`validate_one`);
- scoring evaluation modes: scored held-out runs default to `blind`; visible
  probes, gold source/tests/mutants, and evaluation feedback never enter the
  planner or invariant/test-generation prompts. Blind mode withholds visible
  probes from planner workspace/task/prompt templates, generates invariant tests
  one-shot in a sanitized workspace, and freezes them before baseline/coverage/
  mutation evaluation (no baseline-failure repair or partial salvage). Report
  metadata includes `evaluation_mode`, `planner_workspace_has_tests`,
  `generation_feedback_used`, `salvaged_tests`, and per-mutant diagnostics.
  `test_aware` remains an explicit legacy diagnostic mode
  (`--evaluation-mode test_aware` / `DESIGN_HELDOUT_EVALUATION_MODE`);
- clarification recovery matches only asked questions (exact normalized key,
  explicit oracle `question_aliases`, or local CPU semantic lookup
  `harness/design/semantic_lookup.py` when cosine distance to a fixed-document
  question+answer is <= 0.32 calibrated cutoff); unmatched questions fail
  closed and no full answer file is injected. A quick citation-checked contract
  clarification pass (`harness/design/contract_question_check.py`) resolves only
  questions explicitly answered by the initial contract's own clauses (verbatim
  evidence validated against contract values, never `open_questions`/tests/gold),
  before stopping for user clarification; `--mode auto|autonomous|recovery` separates
  autonomous and clarification-assisted passes in `summarize_report`; frozen
  cases carry `expected_autonomous_status`, and clarification stops are treated
  as acceptable/preferred outcomes (`expected_clarification_stop` or a
  non-failing `clarification_stop` note recorded in `clarification_notes`)
  rather than failures;
- grading-only paired controls live in `design_heldout_controls.py` and
  `tools/test_design_heldout_controls.py` / `test_contract_eval_parity.py`:
  valid paraphrases/representations pass 1.0, invalid contracts and
  keyword-collision statements fail with expected outcome classes;
- `--selftest` reports 24/24 held-out cases passed with strict mutation score
  1.0, baseline pass 24/24, contract/invariant rubrics 1.0; `--run --port` is the
  live-model equivalent under gpuq with portable CLI/env configuration in
  `design_heldout_live_run.py` (including `--no-fail-fast` for full sweeps;
  `--parallel` / `DESIGN_HELDOUT_PARALLEL` defaults to 7 streams, capped by
  server `-np` and the KV context reserve; fail-fast runs force 1 stream);
  leakage/hygiene audits check held-out data and fixture vocabulary never enter
  prompts.
- Tests: `tools/test_design_heldout_bench.py`,
  `test_design_heldout_freeze.py`, `test_design_heldout_controls.py`,
  `test_design_heldout_clarification.py`, `test_design_heldout_hardening.py`,
  `test_contract_eval_parity.py`, plus leakage/hygiene checks in
  `tools/test_no_gold_leakage.py` and `tools/test_oracle_free_hygiene.py`.
