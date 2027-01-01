> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel runs. This page is an implementation plan/evidence note, not the canonical onboarding or operating rules.

# Generic Branch-Isolation Plan (Workstreams 1 + 2 + 3)

## Objective

Improve generated tests so each stated validation, rejection, transition, or
state-selection branch is exercised where that branch is the sole deciding
condition. The motivating failure pattern is generic:

- a rejection branch is only tested in a state where another precondition
  already determines the outcome, masking the intended branch;
- an operation over an ordered/identity-bearing collection is only tested on
  one position (for example the first/default element), so an implementation
  that always selects that position survives mutation testing.

The changes below must be entirely generic: public-contract/invariant driven,
no held-out fixture IDs, package/symbol names, phrase lists, or domain-shaped
branches in `harness/`.

## Non-Goals

- No task-specific keyword rules or special cases.
- No extra model call/pass for branch isolation (fold into existing generation
  and semantic-audit calls).
- No mutation-result feedback inside the blind held-out freeze; mutation-guided
  repair is out of scope.
- No fixture changes and no weakening of existing public validation.

## Workstream 1: Generic Branch-Isolation Obligations and Coverage Metadata

### Goal

Give generation and audit a generic representation of branch-isolation
expectations derived only from public contract/invariant clauses, and verify
coverage through existing obligation mechanisms.

### Design

Create a small neutral module, e.g.
`harness/invariant/support/branch_isolation.py`, containing:

- A generic `BranchExpectation` shape:
  - `id` / parent obligation id,
  - `condition_text` (verbatim public clause fragment),
  - `outcome_text` (stated return/raise/state result),
  - `background_preconditions` (other stated preconditions that must remain
    valid/non-triggering),
  - `state_observation` (state/unchanged-state assertion required by public
    text, if any),
  - `variation_axis` (`position|state|membership|boundary|other` only when
    explicitly implied by the public clause),
  - `source_ref` (contract/invariant clause span).
- Extraction helpers that reuse existing **public** clause decomposition from
  `case_obligations.py` / `invariant_contract.py` and public contract fields;
  do not add phrase blocklists or domain keyword categories. If a clause
  cannot be decomposed unambiguously, return no expectation (fail closed).
- Rendering into the existing obligation card/case matrix:
  - For each extracted condition/outcome clause, show the isolation rule:
    test this branch with all other stated preconditions satisfied and
    non-triggering; assert both outcome and any stated state effect.
  - When public text states behavior over a collection/ordered/identity-bearing
    input, render a generic position/state variation requirement only if the
    clause unambiguously calls for it; otherwise skip.
- Reuse existing `covers`/intent obligation plumbing; add branch-isolation
  obligations as ordinary public obligations where the clause is sufficiently
  explicit, so existing `case_coverage.py` checks whether each expected branch
  has at least one test mapped to it. Do not introduce a separate hidden
  scoring rule.
- Keep any new validator checks structural/metadata-only (presence of mapped
  branch obligation, no hard-coded semantic pattern matching).

### Constraints

- New module <=1000 lines; no broad exceptions.
- Do not grow `tools/test_oracle_free_hygiene.py` forbidden vocab; add new
  prompt-bearing modules to `BLIND_PROMPT_MODULES` so purity checks cover them.
- Keep `invariant_obligations.py` source-derived cards out of blind mode; blind
  generation must use only public contract/invariant facts.

## Workstream 2: Fold Branch-Isolation Guidance into Existing Generation Prompts

### Goal

Instruct the generator to construct isolating tests without adding an extra
model call.

### Design

- Update existing prompt text in place where possible to preserve frozen line
  caps:
  - `harness/invariant/prompts.py` is at 1026/1027 lines; modify existing
    string content only, keeping physical line count <=1027.
  - Reuse/extend the existing blind-generation validation-rule sentence rather
    than appending new lines to frozen modules.
- Add generic guidance (exact wording can be refined in tests):
  - For every stated validation/rejection/transition rule, construct a case
    where that rule is the **sole deciding condition**; all other stated
    preconditions must be satisfied or non-triggering.
  - Never rely on a state that already triggers a different rejection branch to
    exercise the target rejection; full/invalid states must not mask another
    condition.
  - On rejection/error paths, assert both the documented outcome and the
    documented unchanged/unchanged-state observation when public text states
    state behavior.
  - For operations whose public behavior depends on membership, identity,
    ordering, or position in a collection, cover representative positions
    (first/middle/last or present/absent as applicable by stated semantics)
    instead of only one setup; parameterize rows when the matrix is
    repetitive.
  - Include one row per distinct decision branch rather than several rows that
    all exercise the same early-return condition.
- If Workstream 1 renders branch expectations in the obligation card, the
  prompt naturally includes the contract-specific branch list; no new prompt
  field/schema is required from the model.
- Ensure no new fixture/domain words are introduced; use only abstract
  condition/outcome/state/position terminology.

## Workstream 3: Semantic-Audit Branch-Isolation Lens

### Goal

Add a generic review lens to the existing semantic audit model pass so it
flags tests that cover a clause but fail to isolate a stated branch, without
an extra model call.

### Design

- Add a new small helper module, e.g.
  `harness/invariant/support/branch_audit.py`, for generic lens instructions
  and optional structured branch-coverage parsing/formatting.
- Fold the lens into existing `SEMANTIC_CHECK_SYS` / semantic message content:
  - Because `harness/design/test_audit.py` is at its frozen 2946-line baseline,
    make line-neutral edits: replace/extend existing string content in place,
    or extract an existing prompt-assembly slice to the new helper module so
    net physical lines never exceed 2946.
- Lens instructions:
  - Build a branch list only from the supplied public contract/invariant text.
  - For each explicit condition/outcome branch, determine whether some
    existing test exercises that branch as the sole deciding condition with
    other preconditions valid/non-triggering.
  - Check whether stateful rejection/transition tests assert the stated
    post-state/unchanged state.
  - For membership/ordering/identity behavior stated in public text, check
    whether tests exercise more than the default/first position when a
    different position would distinguish an alternative implementation.
  - Report only objective gaps as existing `spec_violating_passes_tests`
    findings using the current finding schema: exact public quote, existing
    test name(s), concrete alternate implementation/behavior that passes current
    tests while violating the isolated branch, problem, and minimal fix.
  - If the public behavior is ambiguous or the branch cannot be derived
    unambiguously, omit the finding (`uncertain`). Never invent requirements.
- Keep findings inside the existing filter/revision/guard pipeline. No new
  scoring path or blocking validator rule is required.
- Optional metadata: include a compact `branch_isolation` summary in semantic
  audit entries for observability without changing existing required schema;
  unknown fields must be ignored safely if absent.

## Testing Plan

Add neutral synthetic CPU tests in a new file (e.g.
`tools/test_invariant_branch_isolation.py`) and register it in
`tools/run_cpu_checks.py`:

1. **Workstream 1 synthetic cases**
   - Explicit condition/outcome clauses produce generic isolation
     expectations with verbatim source text.
   - Ambiguous/noisy prose produces no expectation (fail closed).
   - Rendered obligation cards contain the generic isolation instruction and do
     not invent position/state requirements absent from public text.
   - Existing case coverage accepts suites mapping all expected branch
     obligations; missing branch mapping is reported only for explicit
     obligations.
2. **Workstream 2 prompt tests**
   - Blind/source-aware prompts contain the sole-deciding-condition, no-masking,
     state-assertion, position-variation, and parameterization guidance.
   - Prompt-hygiene/generality scans pass; no held-out vocab/phrases; line caps
     (`prompts.py <= 1027`) preserved.
3. **Workstream 3 scripted audit tests**
   - Scripted chat function returns branch-isolation findings in existing
     format; verify findings flow through filter/revision/guard metadata.
   - Positive control synthetic suite with isolated branches yields no finding.
   - Masked-branch and first-position-only synthetic test descriptions yield a
     concrete finding; ambiguous public text yields none.
   - Existing audit tests and CPU gates remain green.

## Validation and Rollout

1. Run targeted new tests plus existing invariant/audit/purity/generality tests.
2. Run `tools/run_cpu_checks.py --with-invariants`; require all green.
3. Run `buildchain/verify_public_validation_false_flags.py`; require 69/0.
4. Run quality ratchet and onboarding docs checks.
5. Run a comparison full sweep after the active sweeps finish; inspect:
   - pass/strict counts,
   - generated test count/parametrized rows,
   - semantic audit findings/duration,
   - mutation-score improvements and any new false-positive blockers.
6. Keep changes if pass rate holds and mutation sensitivity improves without
   excessive token/time growth; otherwise tune prompt wording/obligation
   extraction conservatively (still generic).

## Acceptance Criteria

- All three workstreams are implemented without task-specific terms or
  fixture-shaped heuristics in `harness/`.
- No extra model calls are added; generation and semantic-audit call counts
  remain unchanged.
- Explicit public condition/outcome clauses get isolation guidance; ambiguous
  prose fails closed.
- Semantic audit reports masked/missing-isolation tests using the existing
  public-quote/finding pipeline.
- Full CPU gates, 69/0 false-positive audit, quality ratchet, line caps, and
  onboarding docs are green.
- Held-out fixtures remain unmodified.

## Implementation Status (2026-12-31)

Implemented generically:

- `harness/invariant/support/branch_isolation.py` (551 lines) and
  `branch_audit.py` (165 lines): neutral branch-expectation extraction from
  explicit public clauses, generic case-matrix/prompt rendering, and the
  semantic-audit branch lens.
- `case_obligations.py` / `invariant_contract.py`: ordinary `kind="branch"`
  obligations and statement-derived branch rows; ambiguous text fails closed.
- `case_coverage.py`: structural metadata-only `missing_branch_obligation`
  check only for explicit branch obligations.
- `harness/invariant/prompts.py`: in-place string-only generation guidance;
  line count unchanged at 1026/1027.
- `harness/design/test_audit.py`: semantic-audit branch lens and optional
  `branch_isolation` metadata; line count 2931/2946.
- New prompt modules added to `BLIND_PROMPT_MODULES`; new
  `tools/test_invariant_branch_isolation.py` (12 neutral tests) registered in
  `tools/run_cpu_checks.py`.
- Targeted verification: 31 passed in independent rerun (branch isolation,
  audit speedups, purity, hygiene); 69/0 public false-positive audit; quality
  ratchet and all line caps green. Full CPU suite remains to be rerun after the
  active GPU sweep completes.
