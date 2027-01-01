> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel runs. This page is an implementation plan/evidence note, not the canonical onboarding or operating rules.

# Implementation Plan: Constrained Logic Verifier + Pure Local Helper Evaluation

## Objective

Implement two complementary layers for generated-test validation:

1. **Deterministic pure local helper evaluation** (hard, spec-only check)
   - Detects internally contradictory assertions when a test's own pure
     test-local helper evaluates to a different concrete value than a
     literal/parametrized expectation.
   - Already specified in
     `docs/plans/PURE_LOCAL_HELPER_EVALUATION_PLAN.md`; this document covers
     its integration alongside the verifier workstream.

2. **Constrained probability verifier** (`system 0` style heuristic)
   - Produces calibrated probabilities over a small label grammar such as
     `APPROVE` / `DISAPPROVE` / `UNSUPPORTED` for reasoning steps and
     assertion-heavy lines.
   - Used initially as a **triage/flagging heuristic** to route suspicious
     lines to deterministic checks or audit review, not as a truth oracle or
     sole blocking gate.
   - Supports a zero-shot prompted provider first and an optional trained
     linear/MLP hidden-state head later.

Both workstreams must remain generic and public-only: no held-out fixture IDs,
phrases, package/symbol names, or task-specific rules in `harness/`.

## Non-Goals

- Do not replace deterministic validation or model audit with a learned score.
- Do not train on held-out benchmark fixtures, gold tests, or implementation
  source.
- Do not execute target code, filesystem, network, time/random APIs, or
  arbitrary generated Python in the validator process.
- Do not add model/GPU calls to CPU-only tests or default offline benchmark
  runs.
- Do not block tests based solely on an uncalibrated verifier probability.

## End-to-End Flow

```text
generated reasoning trace + test code
        |
        v
deterministic public validators
  - AST/contract/size/quality checks
  - pure local helper contradiction check (hard blocker)
        |
        v
optional constrained logic verifier (feature-flagged, budgeted)
  - score selected segments/lines over APPROVE/DISAPPROVE/UNSUPPORTED
  - aggregate per assertion/test as calibrated risk
        |
        +-- low risk / APPROVE: continue
        +-- high DISAPPROVE / low confidence: warning + targeted review
        +-- definite deterministic contradiction: existing blocker/recovery
        |
        v
static recovery / audit diagnostics (test-blind, public-only)
```

The deterministic helper check ships first and works with the verifier
disabled. The verifier can later escalate cases into existing deterministic
checks or audit review without changing the deterministic contract.

## Workstream A: Pure Local Helper Evaluation

Detailed design and mitigations are in
`docs/plans/PURE_LOCAL_HELPER_EVALUATION_PLAN.md`.

### Modules

- **New** `harness/invariant/support/pure_imports.py`
  - Strict deterministic stdlib import allowlist.
  - Opaque imported-symbol markers (unused safe imports do not break
    evaluation; used unsupported symbols fail closed).
  - Optional explicit pure adapters for selected stdlib helpers.
- **Update** `harness/invariant/support/pure_eval.py`
  - Replace blanket import rejection in function/module evaluation with the
    safe resolver.
  - Add optional deadline/total-step budget support.
  - Keep file at or below the 1000-line module cap by extracting existing
    slices into the new module where needed.
- **Update** `harness/invariant/support/pure_assertion_checks.py`
  - Evaluate isolated copies of rows/constants.
  - Track value provenance (literal/known value vs local helper call).
  - Emit `contradictory_result_assertions` when both sides evaluate to
    definite differing values; include both values, the row, and helper call.
  - Skip on any unknown/unsupported/limit/mutation/exception path.
- **New tests** `tools/test_invariant_pure_local_helpers.py`, registered in
  `tools/run_cpu_checks.py`.

### Milestones

1. **A1 — Safe imports + isolation**
   - Implement `pure_imports.py` and minimal `pure_eval.py` hook.
   - Add isolated literal env copy and input-mutation detection.
2. **A2 — Helper contradiction check**
   - Wire helper side evaluation into `_pure_assertion_conflicts`.
   - Add provenance-aware diagnostic and per-test evaluation budgets.
3. **A3 — Tests + offline replay**
   - Synthetic positive/negative/resource/mutation tests.
   - Replay saved sweep test corpora: flag the known contradictory row; zero
     new findings on passing suites; 69/0 false-positive audit.

## Workstream B: Constrained Probability Verifier

### B1. Label grammar and scoring contract

Use one versioned grammar shared by prompted and head-based providers:

- `APPROVE` — segment appears internally consistent / supported by the
  provided public contract and preceding context.
- `DISAPPROVE` — segment contains a likely logical/arithmetic/consistency
  contradiction.
- `UNSUPPORTED` — verifier cannot judge from the provided context or lacks a
  reliable basis.

For prompted generation, constrain output to exactly one allowed label token
or parse only an exact match. For logits/probabilities:

- Normalize over the three allowed labels only.
- Record `p_approve`, `p_disapprove`, `p_unsupported`, entropy, and top-label
  margin.
- If probabilities are unavailable from a provider, treat the result as a
  label-only warning with no calibrated numeric threshold, or mark
  `UNSUPPORTED`; do not synthesize confidence from text.
- Score schema (new module):

```json
{
  "segment_id": "test_name:line_start-line_end",
  "kind": "reasoning_step|assertion|param_row",
  "labels": {"approve": 0.1, "disapprove": 0.8, "unsupported": 0.1},
  "entropy": 0.92,
  "scorer": "prompted:v1",
  "model_id": "...",
  "budget_used": {"segments": 1, "tokens": 240}
}
```

### B2. Providers

Implement a provider-neutral interface:

```python
score_segments(segments, context) -> list[VerifierScore]
```

#### Provider 1: Prompted zero-shot verifier (first)

- Build the verifier prompt in a new module (do not grow frozen/oversized
  prompt files unnecessarily).
- Provide only:
  - public contract/invariant excerpt relevant to the test,
  - current test/assertion excerpt,
  - the line/segment under review,
  - preceding segment summary if needed.
- Ask for strict single-label output from `APPROVE`, `DISAPPROVE`,
  `UNSUPPORTED`; expose probabilities only if the model/API provides
  logits/logprobs or constrained token probabilities.
- No chain-of-thought requirement from the verifier; short rationale is
  optional and never trusted as proof.
- Keep separate from the main generation/audit chat call; inject through an
  optional `verifier_fn` so fake/scripted tests and CPU checks make no network
  or GPU calls.

#### Provider 2: Linear/Mlp hidden-state head (optional, after data exists)

- Add an inference adapter that returns pooled hidden states at segment/line
  boundaries (last-token, mean-pool, or both) plus optional handcrafted
  features (line kind, presence of local helper call, numeric literal count,
  deterministic-check outcome, entropy of generation).
- Start with a linear softmax probe over hidden states. Add a small MLP
  (one hidden layer, dropout/weight decay) only if offline metrics show
  improvement over linear.
- Output logits over the same three-label grammar; store checkpoint version
  and preprocessing metadata.
- Training/data pipeline lives outside runtime `harness/` (e.g.
  `buildchain/` or research tooling) and must not use held-out fixtures.

### B3. Calibration and training-data plan for the head

1. Build a **generic synthetic verification corpus** from public, neutral
   code/test patterns:
   - arithmetic and formatting expectations,
   - sorted/topological/order-tie expectations,
   - string/list/dict transformations,
   - reference-helper calculations,
   - clean vs deliberately corrupted target lines.
2. Corruption categories:
   - wrong literal expectation,
   - off-by-one/arithmetic mistake,
   - swapped arguments or variables,
   - inconsistent helper vs literal expectation,
   - missing boundary/condition,
   - unsupported/ambiguous line requiring `UNSUPPORTED`.
3. Label sources:
   - deterministic ground truth for synthetic expected values,
   - optional counterfactual downstream test outcome,
   - explicit `UNSUPPORTED` labels for cases not decidable from context.
4. Split by pattern/template family, not random row only, to measure
   generalization. Keep a calibration set separate from test set.
5. Metrics:
   - precision/recall and precision at candidate thresholds per label,
   - AUROC/PR for `DISAPPROVE` vs others,
   - calibration (ECE/Brier) after temperature scaling/isotonic calibration,
   - false-positive count on the 69-probe audit and historical clean traces.
6. Never train on or tune thresholds against held-out fixture trajectories.

### B4. Threshold and integration policy

Feature-flag the entire verifier workstream and default it **off** for
CPU/offline/held-out benchmark runs until explicitly enabled.

Modes:

1. **`off`** (default): no extra calls, no behavior change.
2. **`warn`**: attach scores/flags as warnings/metadata only.
3. **`escalate`**: high-confidence flags trigger targeted deterministic
   checks or audit-review prioritization; still not a direct blocker.
4. **`block`** (only after calibration and review): block only when a
   high-confidence rule is validated at the required precision and false-
   positive budget. Deterministic blockers always remain independently
   authoritative.

Aggregation:

- Score assertion/param-row segments preferentially; reasoning-step scoring is
  optional context.
- Aggregate per test with max-risk and top-k flags rather than multiplying
  line probabilities.
- Check only a bounded number of high-risk/high-value segments per test; skip
  trivial or already deterministic-blocked tests.
- Cache by `(model_id, scorer_version, prompt/segment hash)`.

Budgets and failure handling:

- Hard caps: max segments per test/case, max tokens per segment/case, max
  wall-clock timeout per call/case, max retries.
- On timeout/error/unparseable/unsupported provider output: degrade to
  warning/skip; never block and never fail the whole validation run.
- Record verifier metadata (provider, latency, budget use, skip reason) for
  cost and calibration analysis.
- Do not call the verifier from CPU-only test paths; inject `verifier_fn` in
  tests to use deterministic fakes.

### B5. Integration points

- **Pure helper check:** already part of
  `public_contract_checks.public_contract_conflict_problems` via
  `pure_assertion_checks`; no new public-validator wiring beyond that path.
- **Verifier:** new support module(s), e.g.
  `harness/invariant/support/logic_verifier.py` for schema/budget/cache/
  aggregation and optional provider adapter. Call it from an optional
  orchestration hook where a real `chat_fn`/model scorer exists, guarded by
  config. Do not add live model calls inside the deterministic
  `public_validator` default path.
- Avoid growing frozen oversized modules unless a tiny hook replaces/extracts
  equivalent lines; keep quality ratchet green.

## Phased Delivery

### Phase 0 — Baseline and contracts

- Record current validation wall time, CPU gate count, false-positive audit
  69/0, quality-ratchet state.
- Define label enum, `VerifierScore` record, config schema, and feature-flag
  defaults (`pure helper on`, `logic verifier off`).
- Confirm test-blind boundary for both workstreams.

### Phase 1 — Implement Workstream A (pure helper evaluation)

- Complete A1–A3 from the detailed helper plan.
- Add offline replay and regression tests.
- Ship behind normal deterministic validation; no model dependency.

### Phase 2 — Implement verifier plumbing + prompted provider

- Add `logic_verifier.py` schema, label parsing/normalization, budgets,
  caching, and aggregation.
- Add prompted provider behind an injected scorer interface; no live calls by
  default.
- CPU tests with deterministic fake scorer verify:
  - valid label/probability parsing,
  - `UNSUPPORTED`/malformed output skips,
  - budget/timeout fallback,
  - warn/escalate/block mode thresholds,
  - default-off no-op behavior.

### Phase 3 — Offline calibration of prompted verifier

- Build generic synthetic verification corpus and corruption taxonomy.
- Evaluate prompted verifier precision/recall/calibration and latency on that
  corpus plus historical clean traces.
- Tune warning/escalation thresholds; keep blocking disabled until precision
  and false-positive gates are met.
- Measure marginal wall time and token/GPU-call cost.

### Phase 4 — Optional linear/MLP hidden-state head

- Add inference/telemetry interface for pooled line/segment hidden states
  without changing generation behavior when disabled.
- Train linear baseline and compare to prompted verifier and MLP.
- Package versioned checkpoint/calibration; add deterministic evaluation
  script.
- Only enable if it materially improves cost/latency at equal or better
  precision/false-positive rate.

### Phase 5 — Controlled rollout

- Enable `warn` in real runs; monitor flag rate, precision samples, latency,
  and recovery behavior.
- Enable `escalate` to route high-risk triage flags to review/deterministic
  checks.
- Consider `block` only after explicit calibration gate and review; keep
  immediate config rollback to `off`.

## Verification and Acceptance Gates

### Workstream A (blocking deterministic)

- Synthetic unit tests for matching/conflicting helpers, safe imports,
  unsupported constructs, mutation isolation, resource limits, and
  determinism.
- Offline replay catches the known H19-style contradictory helper assertion
  and adds zero findings on historical passing suites.
- `buildchain/verify_public_validation_false_flags.py` remains **69/0**.
- `tools/run_cpu_checks.py --with-invariants` green; quality ratchet green;
  onboarding docs green.

### Workstream B (heuristic, default off)

- CPU tests verify default-off behavior and all budget/error/mode paths with
  fake scorers; no network/GPU calls in CPU suite.
- Calibration report includes precision/recall/AUROC/PR/ECE and threshold
  tables on the generic synthetic corpus.
- Zero added blockers on the 69 false-positive probes and historical passing
  suites in `warn`/`escalate` modes.
- Measured added latency/token usage stays within configured per-case budget;
  scorer failure/timeout never blocks.
- Any trained head has a reproducible data manifest, checkpoint hash,
  calibration artifact, and no held-out overlap.

## Rollback and Safety

- Pure helper evaluation is deterministic and independently testable;
  unsupported constructs always skip.
- Logic verifier is config-gated and default off; changing mode to `off`
  removes all model calls and behavior changes immediately.
- Provider errors/timeouts/unknown labels degrade to `UNSUPPORTED`/skip.
- No test expectation is ever rewritten from a helper result or verifier score
  without an explicit recovery/audit path using the public contract.

## Implementation Status (2026-12-31)

### Workstream A — completed (deterministic, CPU-only)

- `harness/invariant/support/pure_imports.py`: deterministic stdlib import
  allowlist, opaque imported-symbol markers, bounded literal cloning,
  sandboxed helper evaluation with per-test caps/memoization/mutation and
  set-order checks, and shared pure-evaluator safety tables.
- `harness/invariant/support/pure_eval.py`: safe import binding for helper and
  module scopes, optional deadline and unordered-iteration tracking; remains
  under the 1000-line cap (998 lines).
- `harness/invariant/support/pure_assertion_checks.py`: helper-call
  evaluation on isolated row/constant/env copies, provenance tracking, and
  detailed internal-inconsistency diagnostics under
  `contradictory_result_assertions`.
- `tools/test_invariant_pure_local_helpers.py`: 24 neutral synthetic tests
  covering positive/negative controls, imports, unsupported constructs,
  mutation/alias isolation, limits, determinism, f-string fail-closed
  behavior, resource bounds, exception boundaries, control flow, equality
  semantics, memoization safety, and annotation builtins.
- Offline replay: the H19 contradictory row is flagged by public validation.
  Historical sweep46 produced only that finding; historical sweep44 produced
  only a different baseline-failing internal contradiction. No passing test
  suite was newly blocked.

### Workstream B — phases 1-2 completed (default off, injected scorer only)

- `harness/invariant/support/logic_verifier.py` and
  `logic_verifier_safety.py`: label enum, strict grammar parsing,
  overflow-safe probability normalization/validation, score sanitization,
  entropy/margin recomputation, score schema, config/env flags with clamped
  maxima, bounded cache/budgets/retry/token accounting, aggregation, and
  off/warn/escalate/block modes (block requires calibration validation and an
  explicit threshold).
- `harness/invariant/support/logic_verifier_provider.py`: public-only context
  and assertion segment extraction, bounded single-label prompt builder,
  provider output parser (labels, probability/logprob maps and token records),
  prompted provider using only an injected callable, and deterministic fake
  provider.
- `harness/invariant/support/public_validator.py`: optional verifier provider
  config/cache hook; default state remains no-op with no model calls.
- `tools/test_invariant_logic_verifier.py`: 25 neutral synthetic tests
  including default-off/no-call, fail-open errors/timeouts, budgets, cache,
  malformed/overflow/deeply-nested outputs, provider score sanitization,
  modes, aggregation, and public-validator integration.
- Final gates after hardening audit: `run_cpu_checks.py --with-invariants`
  **1052 passed**, 69-probe false-positive audit **69/0**, quality ratchet
  green with zero broad-exception or line-cap violations; all new/modified
  modules are at or below 1000 lines.
- Phases 3-5 (live prompted-verifier calibration corpus/results, optional
  hidden-state linear/MLP head training, and controlled production rollout)
  remain pending because they require a live model/head/calibration artifact;
  no live model/GPU calls were made for the CPU implementation and verification.
