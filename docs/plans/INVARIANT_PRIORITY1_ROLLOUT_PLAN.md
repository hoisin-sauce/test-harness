# Priority 1 Invariant Quality Rollout Plan

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md`
> and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for
> task/kernel/restore runs. This page is a subsystem/research plan, not the
> canonical onboarding or operating rules.

Date: 2026-12-29

Scope: Priority 1 from `docs/plans/INVARIANT_FUNCTIONAL_IMPROVEMENT_PLAN.md`.

Goals:

1. Prefer relational / invariant assertions over hardcoded literals.
2. Prefer minimal suites mapped to required obligations over speculative suites.
3. Tighten planner contract and invariant quality.

Rollout rules:

- Keep held-out evaluation blind: no source, gold tests, visible probes,
  mutants, baseline tails, coverage, or evaluation feedback in prompts or
  recovery.
- Keep all guidance generic; no task IDs, fixture symbols, or domain-specific
  phrases in core harness code or prompts.
- Start new quality checks as warnings; keep only high-precision structural
  contradictions blocking.
- Preserve compatibility facades, CLI/env schemas, and legacy sourced prompt
  behavior where possible.
- Add CPU regression tests for every behavior change.

## Workstream A — Relational / invariant assertions

### Prompt and contract-card guidance

- Update `harness/invariant/prompts.py`:
  - add explicit assertion priority to `BLIND_GENERATOR_SYS`:
    1. derive expected values from public contract formulas/rules and stated
       relations (equivalence, idempotence, round-trip, ordering, membership,
       state transition, copy isolation);
    2. use literal expected values only for explicitly stated examples/values;
    3. never hardcode values derivable from a public formula.
  - add minimal-suite guidance: cover required clauses, do not pad to a count,
    consolidate input matrices.
- Update `harness/invariant/support/contract_card.py`:
  - render formulas and examples as readable guidance and state that formulas
    should be evaluated over inputs; examples are additional checks.
- Mark statement obligations:
  - `invariant_contract.statement_obligations` tags clauses as
    `required: true` and hints as `required: false`.
  - `statement_obligation_card` labels REQUIRED clause vs OPTIONAL hint and
    instructs not to create standalone tests for hints.

### Deterministic assertion quality diagnostics

- Add `harness/invariant/support/assertion_quality.py`:
  - classify AST assertions as relational, literal-expected, exception, weak;
  - map imported contract calls to contract exports;
  - warn when a test asserts a literal result for a symbol that has a public
    formula (formula-derived relation preferred);
  - warn when an invariant contains relational language but the test suite has
    no relational assertion;
  - expose stats for reporting.
- Wire into `public_validator.validate_public_tests` and per-invariant
  benchmark reporting. Warnings only; no hard block until A/B evidence.

## Workstream B — Minimal obligation-mapped suites

- Keep required clause coverage blocking in `test_sizing.py`.
- Add warnings for:
  - `hint_only_test` / `unmapped_test` when metadata is required and a test
    covers no required clause;
  - stats for `required_clause_count`, `covered_required_clause_count`,
    `hint_only_tests`, `unmapped_tests`, `tests_per_required_clause`,
    `multi_clause_tests`.
- Downgrade duplicate-intent and parameterization consolidation findings to
  warnings (exact duplicates remain auto-deduped), avoiding recovery exhaustion
  on soft style issues such as the H14 `duplicate_test_intent` case.
- Preserve existing structural blocking checks: syntax, uncovered required
  clauses, unknown obligation IDs, missing metadata, malformed parametrize rows,
  unused parametrize arguments, weak AST guards.

## Workstream C — Planner contract/invariant quality

- Strengthen prompts in `tools/design.py`:
  - `CONTRACT_SYS`: falsifiable invariants, precise observable behavior, exact
    exception classes/conditions, no vague wording, no duplicate/overlapping
    invariants, formula/examples only when spec-grounded.
  - `SUPERVISOR_SYS` and `ALIGN_CRITICS["contract"]`: flag vague/unfalsifiable,
    duplicate/contradictory invariants, missing boundaries/errors/defaults, and
    formula/example inconsistency.
  - `REPAIR_SYS`: targeted fixes preserving passing items.
- Add deterministic planner checks in `tools/design_contract.py`:
  - formula syntax and allowed identifiers only;
  - formula identifiers must be signature parameters;
  - examples must have valid args/kwargs shape and match signature;
  - formula/example results must agree;
  - duplicate normalized invariant statements are rejected.
- Reuse safe formula evaluation helpers (no arbitrary code execution).

## Verification and rollout

1. Run targeted CPU tests:
   - blind prompt tests
   - contract-card tests
   - obligation tests
   - test-quality / assertion-quality tests
   - sizing/dedupe tests
   - static recovery tests
   - design contract co-design tests
2. Run full `tools/run_cpu_checks.py --with-invariants`.
3. Run purity/hygiene/freeze/refactor checks and quality ratchet.
4. Once the running H1–H24 sweep finishes, run a fresh A/B with the new prompt
   and warning settings before promoting any warning to a blocking gate.

## Acceptance criteria

- [x] Blind prompt states relational-first assertion hierarchy and minimal
      required-clause suite policy.
- [x] Contract card renders formula/example guidance.
- [x] Obligations distinguish required clauses from optional hints.
- [x] Assertion-quality diagnostics report literal-with-formula and missing
      relational assertions as warnings.
- [x] Sizing reports hint-only/unmapped tests and no longer fails on duplicate
      intent warnings alone.
- [x] Planner prompts require falsifiable, non-duplicative invariants and
      consistent formula/examples.
- [x] Deterministic contract checks validate formula syntax/parameters,
      example shape/consistency, and duplicate invariants.
- [x] Regression tests added and full CPU suite passes.

## Execution record (2026-12-29)

Implemented:

- `harness/invariant/prompts.py`: relational-first assertion hierarchy and
  minimal required-clause suite policy in blind prompt.
- `harness/invariant/support/invariant_contract.py`: `required` clause vs
  optional hint metadata and labelled obligation card.
- `harness/invariant/support/contract_card.py`: readable public formula,
  example checks, and assertion guidance.
- `harness/invariant/support/assertion_quality.py`: warning-only assertion
  classification and formula/literal/relational diagnostics; wired into
  `public_validator.py` and held-out per-invariant reporting.
- `harness/invariant/support/test_sizing.py`: required-clause mapping stats,
  hint-only/unmapped warnings, duplicate-intent and consolidation findings
  downgraded to warnings; required-clause coverage remains blocking.
- `tools/design.py`: planner prompt quality rules for falsifiable,
  non-duplicative invariants and consistent contract rules/examples.
- `harness/design/contract_quality.py` + `tools/design_contract.py`:
  deterministic validation of formula syntax/parameters, example shape and
  formula/example consistency, and duplicate invariant statements.
- `tools/test_invariant_assertion_quality.py`: new assertion quality tests.

Verification:

- Full CPU suite (`tools/run_cpu_checks.py --with-invariants`): passed (rc=0).
- Held-out bench tests: passed (including 24-case selftest).
- Quality ratchet / purity / hygiene / freeze / contract co-design tests:
  passed.

Note: the earlier H1–H24 sweep already running in `job-5712d7ca` loaded the
pre-rollout process modules at startup; its output measures the pre-priority-1
configuration. A fresh sweep is required to measure the effect of this
rollout.
