# Invariant Generator: Path to Functional Reliability

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md`
> and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for
> task/kernel/restore runs. This page is a subsystem/research plan, not the
> canonical onboarding or operating rules.

Date: 2026-12-29

## Purpose

This document captures the current state of the held-out invariant-generation
process, the benchmark evidence gathered so far, and a prioritized plan to get
the process to a genuinely functional level: not just able to generate and run
tests, but reliably producing correct, non-vacuous, spec-grounded test suites
with acceptable latency and recovery behavior.

The held-out evaluation remains test-blind. Nothing in this plan should feed
held-out source, gold tests, visible probes, mutants, baseline tails, coverage
results, or evaluation feedback back into the planner, generator, recovery, or
audit model prompts.

---

## 1. Definition of "Functional"

A practical target for the process:

- **Coverage:** at least 80-90% of H1-H24 pass the static/conformance gates on
  the first or second generation attempt.
- **False rejection:** fewer than 5% of cases fail solely because of soft style
  or sizing warnings.
- **Semantics:** frozen suites should have no baseline-failing tests; tests
  should pass on a correct implementation and reject plausible spec violations.
- **Sensitivity:** accepted suites meet the mutation-score and valid-mutant
  thresholds (ideally strict 1.0 where possible).
- **Recovery:** static recovery succeeds when diagnostics are actionable and
  does not burn the entire budget on unobservable semantic errors.
- **Latency:** median per-case time in the isolated invariant-generator
  benchmark below roughly 2-3 minutes.
- **Thinking cost:** reasoning/thinking is used only where its strict-pass gain
  justifies its added latency.
- **Resume cost:** message-ID resume remains enabled and avoids transcript
  replay/prefill on `finish_reason == "length"` continuations.

---

## 2. Current Evidence

### 2.1 Four-case isolated benchmark (reference planner, static recovery)

Cases: H2, H7, H14, H18. Each cell is one live run per case. The benchmark
isolates invariant generation/recovery/evaluation using reference designs and
invariants, so planner variance does not dominate.

| Config | Pass | Strict pass | Wall total | Predicted tokens | Prompt tokens | Reasoning chars | Continuation turns | Recovery attempts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline (thinking off, resume off) | 3/4 | 1/4 | 319.9s | 10,720 | 14,541 | 0 | 3 | 1 |
| resume_only (thinking off, resume on) | 2/4 | 1/4 | 288.4s (-9.9%) | 15,353 | 5,434 (-62.6%) | 0 | 5 | 2 |
| thinking_only (thinking on, resume off) | 3/4 | 2/4 | 466.0s (+45.7%) | 19,236 | 18,983 | 26,926 | 3 | 0 |
| both | 1/4 | 1/4 | 391.1s (+22.3%) | 18,994 | 8,953 | 25,202 | 2 | 1 |

Per-case observations:

- Baseline: H2 pass non-strict (0.90), H7 pass strict (1.0), H14 fail with
  baseline_ok=false (mutation score 1.0 on passing tests), H18 pass non-strict
  (0.905), recovered once.
- Resume only: H2 pass non-strict (0.90), H7 fail (baseline false, 0.75), H14
  early abort `invariant_static_recovery_exhausted`, H18 pass strict (1.0).
- Thinking only: H2 pass strict (1.0), H7 fail (baseline false, 0.75), H14 pass
  strict (1.0), H18 pass non-strict (0.857).
- Both: H2 pass strict (1.0), H7 fail, H14 fail, H18 fail.

Caveats:

- One live run per config/case; generation and recovery are stochastic, so
  differences of +/- one case are not statistically strong.
- Some prompt-token reductions are inflated by cross-run prompt-cache reuse on
  identical initial prompts within the same server process.
- The baseline config still uses the new transcript continuation fallback and
  existing hardening/public-rule features; it isolates thinking and message-ID
  resume, not the entire pre-hardening codebase.

### 2.2 Predicted-token interpretation

`predicted_n` in the benchmark summary is a total workload counter across
continuation turns and static-recovery attempts, not a per-request overhead.

Example: H14 resume_only generated 7,648 predicted tokens versus baseline
3,617 because it ran three attempts (4,800 + 2,665 + 183) after the initial
generated tests failed sizing, whereas baseline had one attempt (3,617).
The resume path itself did not make each request longer; it changed the
generated output/recovery trajectory.

A useful efficiency comparison should report:

- first-attempt predicted tokens separately from recovery overhead,
- tokens per continuation turn,
- prompt tokens processed versus cache hits,
- recover attempts and why they triggered.

### 2.3 Forced-truncation benchmark

Cases H2 and H7 with a deliberately small initial cap (n_predict=120, max
1600), comparing transcript continuation with message-ID resume:

| Continuation path | H2 result | H7 result | Prompt tokens | Predicted tokens | Wall total | Continuation turns |
|---|---|---|---:|---:|---:|---:|
| Transcript continuation | early `invariant_static_validation_failed` | early `invariant_static_validation_failed` | 3,907 | 2,731 | 38.7s | 2 |
| Message-ID resume | early `invariant_sizing_failed` | execution enforced, baseline false | 10 | 2,938 | 54.3s | 2 |

The resume path avoids transcript resend and prefill (essentially 1 prompt token
evaluated for a continuation in direct server smoke), and preserved more
statically acceptable tests under the forced cap. Neither truncation run passed
because the forced cap was too small, but the resume transport works.

### 2.4 Resume mechanics validated live

- Server resume-by-message-ID works:
  - `/v1/chat/completions` and completion endpoints return an ID (`id` and
    `message_id`).
  - A request with `previous_message_id` and a larger total `max_tokens`
    continues from the stored token sequence.
  - Direct smoke: `'1 2 '` -> `'3 4 5 6 7 8 '` -> `'9 10 11 '`, with the
    server log showing only 1 prompt token evaluated on the resumed slot and
    KV reuse.
  - RNG/exactness smoke matched the continuous sampled sequence (parsed chat
    deltas may normalize boundary whitespace).
- The invariant generator prefers message-ID continuation when available and
  falls back to transcript continuation for fakes/endpoints without IDs.

### 2.5 Known reasoning issue to investigate

In direct reasoning smoke, the reasoning-budget message text appeared in the
reasoning stream and the answer phase started only after multiple continuations,
with content empty in the first two responses. Before making thinking a default
quality lever, verify the reasoning-budget semantics: it should force the model
out of reasoning within the budget and reserve the answer tokens reliably.

### 2.6 Early H1-H24 full sweep observation

A full 24-case sweep is running (4 configs, isolated reference planner, static
recovery). Early baseline results already show:

- H1 pass strict, H2 pass non-strict, H3 fail at evaluation,
- H4 passes after 2 recovery attempts (13,704 predicted tokens),
- H5/H6/H7 pass strict, H8 pass non-strict, H9 pass non-strict with 1 recovery.

Full timing/failure-point trends should be added after the sweep completes, with
per-failure taxonomy counts rather than only pass/fail summaries.

---

## 3. Highest-Leverage Improvements

### Priority 1: Semantic test correctness and contract grounding

The biggest blocker is wrong or over-constrained assertions that pass static
validation and fail baseline evaluation, plus imprecise planner invariants.

Actions:

- Generate tests per contract obligation / invariant clause rather than broad
  "cover everything" tests.
- Require every assertion to derive from a contract behavior sentence, public
  rule/example, or invariant clause.
- Add explicit anti-overconstraint instructions:
  - never invent exception types or unstated validation,
  - never assert exact internal state unless required,
  - prefer relational/invariant assertions over hardcoded values,
  - avoid input ranges outside the documented domain.
- Prefer minimal suites mapped exactly to obligations over large speculative
  suites.
- Where contract metadata includes formulas/examples, check generated literal
  expectations against them before freeze.
- Tighten planner contract/invariant quality: make invariants precise,
  falsifiable, and tied to contract refs; avoid vague universal wording that
  leads generated tests to overreach.

### Priority 2: Gate taxonomy and static-recovery behavior

Observed H14 failure: `invariant_sizing_failed` due duplicate test intents led
to recovery exhaustion and early abort. That is a soft style issue blocking a
hard outcome.

Actions:

- Separate hard gates from soft quality gates:
  - Hard: syntax/AST, undeclared APIs, missing assertions, contract
    conformance contradictions, invalid import/API, no tests.
  - Soft: duplicate intent, metadata style, verbosity, parameterization hints.
- Auto-merge/downgrade duplicate intent and sizing warnings rather than
  spending all recovery turns and aborting.
- Make recovery diagnostics actionable per test: one concrete violation plus a
  minimal patch target; avoid sending large generic blocks that invite
  whole-suite rewrites.
- Stop recovery early when diagnostics are unchanged; cap by diagnostic
  improvement.
- Ensure failure categories reported by the benchmark distinguish static
  formatting failure from semantic/baseline failure.

### Priority 3: Calibrate thinking and fix reasoning-budget behavior

Current thinking results are mixed: strict passes improved in the small sample
(1/4 -> 2/4) but wall time rose ~46% and reasoning was noisy; the direct smoke
showed the reasoning-budget message in reasoning text and answer start delayed
across continuations.

Actions:

1. Fix/verify reasoning-budget behavior and stop message handling.
2. Sweep smaller reasoning budgets (e.g. 300, 600, 1000, 1600) rather than
   assuming 1600.
3. Use thinking selectively:
   - first attempt without thinking,
   - thinking for static recovery or semantic/hard failures,
   - or only for planner contract/invariant generation.
4. Do not enable thinking globally until it demonstrates strict-pass wins that
   justify latency and token cost.

### Priority 4: Keep message-ID resume default; treat it as transport efficiency

Resume works and saves prefill/transcript overhead. Keep it enabled by default,
but do not expect it to fix semantic quality.

Actions:

- Keep `INVARIANT_RESUME=1` default with fallback to transcript continuation.
- Ensure server resume state eviction limits are documented and fallback is
  graceful if state is missing.
- Benchmark resume separately from thinking/mutation outcomes; use unique
  prompts or clear caches so prompt-token savings are not inflated by cross-run
  prompt cache reuse.
- Preserve continuation metadata (attempts, continuation turns, prompt tokens)
  for auditability.

### Priority 5: Selective blind semantic audit/revision

The pre-freeze adversarial test audit exists but is off by default. It is one
of the few remaining blind mechanisms that can catch:

- spec-true implementations that break an over-constrained test,
- spec-violating implementations that pass weak tests.

Actions:

- Enable/benchmark audit selectively when:
  - static validation passes but generated tests have hardcoded expectations or
    many boundary assertions,
  - one static recovery attempt fails,
  - or suites contain multiple tests per invariant.
- Keep audit public-only and no held-out feedback.
- Measure whether audit+revision reduces baseline failures enough to justify
  model-call cost.

### Priority 6: Failure-point observability and triage

Use the full H1-H24 sweep to count failures by class:

1. planner contract/invariant rubric failure
2. generation parse/AST/static validation failure
3. conformance failure
4. sizing gate failure
5. static recovery exhaustion
6. baseline semantic failure
7. mutation-score weakness
8. coverage failure
9. server/reasoning/continuation error

Then optimize the largest bucket instead of tuning globally. Store per-attempt
metrics (predicted_n, prompt_n, continuation_turns, reasoning_chars, recovery
reasons) and per-case failure stages.

### Priority 7: Evaluation throughput (secondary)

Mutation validation currently runs many pytest subprocesses per test/mutant and
is a major part of per-case wall time. Once semantic quality is under control:

- parallelize/batch mutation and coverage validation where safe,
- avoid unnecessary scratch-workspace copies,
- keep evaluation logic unchanged; this is a speed optimization, not an
  efficacy change.

---

## 4. Non-Negotiable Constraints

- Keep held-out evaluation blind; no test/gold/visible/mutant/baseline/coverage
  feedback in generator or recovery prompts.
- Keep core harness generic; no task IDs, fixture symbols, or domain heuristics
  in core prompts/code. Task-specific data belongs under `buildchain/`.
- Fail closed on malformed outputs; do not weaken tests or silently repair
  invalid behavior.
- Add regression tests for every fix.
- Run GPU/model work through `gpuq`; do not edit task/fixture data while a sweep
  is queued or running.
- Preserve CLI/env/result schemas and legacy compatibility facades.

---

## 5. Acceptance Criteria

Before calling the process functional:

- [ ] H1-H24 full sweep shows >=80-90% pass and clear failure taxonomy.
- [ ] Static validation false-rejection rate <5%.
- [ ] No baseline-failing tests in accepted frozen suites.
- [ ] Mutation thresholds met on accepted suites; strict pass trend improves.
- [ ] Static recovery succeeds on actionable diagnostics and does not exhaust on
      soft sizing warnings.
- [x] Reasoning-budget behavior verified: reasoning ends within budget and
      answer tokens are reliably produced (hidden forced-message server fix,
      C++ unit test, and live smoke; see section 7).
- [x] Thinking selected only where cost-adjusted strict-pass benefit is shown
      (24-case A/B showed no gain and higher wall; live/invariant default now
      off, with opt-in `on` and `recovery` modes).
- [x] Resume-by-ID remains default and avoids transcript prefill on truncation
      (graceful transcript fallback added when server state is missing).
- [x] Regression tests cover semantic rejection, gate taxonomy, reasoning
      budget, and message-ID resume.

---

## 6. Open Questions / Decisions Needed

1. Should duplicate-intent and sizing checks be warnings or auto-normalized
   instead of hard gate failures?
2. Should thinking be used only in recovery/planner by default, or on first
   attempt for selected hard cases?
3. What reasoning budget and budget-message behavior are actually reliable on
   the server?
4. Should blind adversarial audit run by default on high-risk suites?
5. What strict-pass target is required for H1-H24 before enabling defaults?
6. How should benchmark metrics handle cross-run prompt-cache reuse and
   per-attempt token accounting?

## 7. Post-priority implementation and benchmark record (2026-12-29)

### Implemented

- **Resume fallback:** `chat_with_continuation` now falls back to transcript
  continuation at the same token cap when server-side `previous_message_id`
  state is missing/evicted, and records `continuation_fallbacks` metadata.
  Server resumable state is bounded by `LLAMA_RESUME_MAX` (default 16); older
  states are evicted LRU and now degrade gracefully to transcript continuation.
- **Thinking policy:** `INVARIANT_THINKING` supports `on`, `off`, and
  `recovery`/`selective`; recovery thinking is toggled per static-recovery phase.
- **Selective blind audit:** `DESIGN_HELDOUT_TEST_AUDIT` supports `0`/off,
  `1`/always, and `selective`. Selective triggers are public-only: static
  recovery used, broad suite (`>2 x invariants`), hardcoded literal
  expectations for public formulas, or literal-heavy suites.
- **Evaluation throughput:** mutation, baseline, coverage and rerun pytest
  subprocesses inside `validate_one` use bounded thread fan-out
  (`INVARIANT_EVAL_FANOUT`, default 4); coverage runner files are unique per
  call so parallel coverage runs are safe.
- **Failure triage:** `classify_failure` and summary `failure_classes` now
  classify planner/rubric, generation/static, conformance, sizing, recovery
  exhaustion, baseline semantic, mutation, coverage, leakage, server and other
  failures.
- **Audit patch safety guard:** `DESIGN_HELDOUT_TEST_AUDIT_GUARD` (default on)
  guards every audit revision patch with public-only, fail-closed checks:
  patches must target only tests named in accepted findings, define exactly the
  named test, pass AST/code-length guards, evidence explicit spec authority
  for newly introduced exception/rejection checks, and receive explicit
  approval from an independent patch verifier model that sees only public
  spec/contract/invariants, findings, original tests and candidate patches.
  Missing, malformed, erroring or uncertain verifier responses reject patches
  and preserve the original tests; metadata records guard decisions and
  rejections without adding new required schema fields. Refinements:
  - per-patch verifier decisions are independent (a global reject cannot veto
    an explicitly approved patch);
  - approvals require a verbatim public `spec_quote` validated against the
    public spec/contract/invariants corpus;
  - deterministic weakening checks detect removed assertions, exception checks
    and parametrize rows; removals require `spec_true_breaks_tests` authority,
    an explicit verifier acknowledgement, a public justification quote, and no
    contradiction with quoted numeric bounds;
  - structurally invalid revision output (for example duplicate function
    definitions) triggers one bounded public-only repair call before fallback;
  - guard verifier calls use thinking with a reasoning budget
    (`DESIGN_HELDOUT_TEST_AUDIT_GUARD_REASONING_BUDGET`, default 2048), and
    approvals with semantic additions require structured expected-value
    derivations (`steps`, `computed`, `matches_patch`);
  - a dedicated bounded semantic-check pass
    (`DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC`, default on, reasoning budget
    default 2048) runs two independent focus passes (value/assertion
    recomputation, then state/default/mutation/ordering tracing), requires
    assertion-by-assertion test coverage and returns trace metadata
    (`semantic_trace_coverage`, `semantic_assertions_checked`,
    `semantic_unverified_tests`); public-only risk analysis prioritizes tests
    with omitted default parameters and multi-step stateful calls, and findings
    merge with the adversarial audit;
  - revision completeness (`DESIGN_HELDOUT_TEST_AUDIT_REVISION_COMPLETENESS`,
    default on) maps accepted findings to candidate patches and performs one
    bounded public-only retry for omitted findings, recording
    `finding_coverage`, `revision_unaddressed_findings`, and
    `revision_unverified_findings`.
- **Leakage identifier-boundary fix:** `audit_leakage` matches visible/gold
  test names as complete identifier tokens instead of raw substrings, avoiding
  false positives when a generated test name merely contains a gold name as a
  prefix (for example `test_exhausted_retries_raise` inside
  `test_exhausted_retries_raises_source_error`).
- **Audit-origin reporting:** execution reports now record
  `baseline_failure_origin` (`generation`, `audit_introduced`,
  `audit_added_failing_test`, `unknown`), `audit_introduced_baseline_failure`,
  `audit_changed_failing_tests`, and pre-audit baseline failures, with summary
  aggregates so guard progress is measurable separately from generation errors.
- **Deterministic semantic checks:** `deterministic_semantics` validates
  literal/parametrized/loop call arguments against public contract parameter
  descriptions (container/pair shapes, scalar types, numeric bounds/ranges),
  blocks tautological assertions, and `assertion_quality` now flags
  literal-only assertion suites. Selective audit triggers also include
  parametrized cases, validation-heavy suites, ordering/tie-break semantics,
  state-isolation semantics, and multi-invariant suites. Negative-test
  `try/except ValueError` validation loops are skipped like
  `pytest.raises`; mixed `list/tuple of unique non-empty str` descriptors are
  checked as string collections rather than nested lists; and all-digits rules
  require an explicit digits-only clause rather than any mention of "digits"
  (so optional `$`/decimal descriptors such as H20 are accepted). Shallow-copy
  tautology checks now cover only identity copies (`list(x)`/`tuple(x)`), not
  transformations like `sorted(x)` or `reversed(x)`; and `public_rules`
  evaluates simple `if` guards per parametrize row so guarded assertions are
  checked only on their active branch. The full deterministic public-validation
  audit (`docs/plans/DETERMINISTIC_PUBLIC_VALIDATION_FALSE_POSITIVE_AUDIT.md`)
  then fixed false flags across test quality/sizing, contract conformance,
  public rules, assertion quality, runtime guards, pytest static checks, test
  preprocessing, and `ast_problems`, while preserving genuine positive
  controls; `buildchain/verify_public_validation_false_flags.py` now asserts
  zero remaining false positives (69/69 fixed) and
  `tools/test_public_validation_false_positive_regressions.py` is the permanent
  CPU regression matrix (11 tests).
- **Optional source-derived self-mutation smoke:** non-blind generation can
  opt in with `INVARIANT_SOURCE_MUTATION_SMOKE=smoke` (or `repair`) and
  `INVARIANT_SOURCE_MUTATION_SMOKE_MAX` (default 12), or
  `--source-mutation-smoke` on `execution.main`; it is off by default and
  only runs when source was visible in the prompt (`include_source=True`), so
  blind held-out generation/recovery is unchanged. Deterministic mutants now
  include default-parameter changes, comparison boundary shifts, `max/min`
  swaps, branch negations/constants, and normalization drops; the smoke
  records score/survivors/operation counts in `source_mutation_smoke` without
  modifying tests, while `repair` can append tests that kill survivors via the
  existing public-source repair path.
- **Typed invariant tests:** generator and blind-generator prompts request
  Python 3 type annotations on generated test functions, helpers and fake
  classes (standard-library typing only, runtime-valid, no undeclared symbols);
  `assertion_quality` reports `typing.test_functions` and
  `typing.fully_annotated_test_functions` as non-blocking stats.
- **Parallel stream defaults:** live held-out full sweeps (`--parallel` /
  `DESIGN_HELDOUT_PARALLEL`), the feature benchmark (`FEATURE_STREAMS`), the
  decoupled full-suite runner (`BENCH_STREAMS`), and A/B sweep runners default
  to 7 concurrent GPU requests. Streams are still capped by server `-np` and
  the KV context budget (`BENCH_STREAM_TOKEN_RESERVE`, default 16384 tokens,
  unified-KV context cap); CLI/env overrides remain supported. Live runs with
  fail-fast enabled still force 1 stream unless `--no-fail-fast` is passed.
- **Runner CLI invariant checks:** `tools/run_tasks.py invariants` runs the
  invariant-generator CPU suite via `tools/run_cpu_checks.py
  --invariants-only` (no kernel/GPU required), with `--with-core`, `-k`,
  `--collect-only`, `--pytest-arg`, and `--python` passthrough. Existing
  `list`/`run`/`resume` commands and schemas are unchanged.

### Benchmark decisions

- **Evaluation fan-out (included as default 4):** CPU replay on 5 saved suites
  (`buildchain/design_heldout_runs/eval-fanout-benchmark.json`) gave 2.8x-3.7x
  faster evaluation with identical verdicts, mutation scores and coverage.
- **Selective audit (enabled by default in live/heldout runner):** controlled
  replay on 6 failed/passing suites
  (`buildchain/design_heldout_runs/plan-features-20261229-bench1/summary.json`)
  selected 4/6, fixed 2 baseline failures (before enforced 1/6 -> after 3/6),
  delta pass +2, mean mutation-score delta +0.119, with no pass regression.
- **Thinking (not enabled by default; default set to `INVARIANT_THINKING=0`):**
  reasoning-budget hidden-message/resume bug was fixed and smoke-verified.
  Budget sweep on 3 cases favored off (2/3 pass) over 300 (1/3), 600 (0/3),
  1600 (2/3), recovery_1600 (2/3), and 1000 was 3/3 but ~1.5x slower. Full
  24-case A/B (`plan-thinking-ab-20261229/summary.json`, job `job-304e088d`,
  fixed server, streams=4) showed off vs on_1000: 14 vs 13 pass, 5 vs 4 strict,
  14 vs 13 baseline-clean, variant wall 418s vs 773s, predicted tokens 44,212
  vs 77,618, reasoning chars 0 vs 125,338. Thinking therefore did not increase
  efficacy and was left off by default.
- **Refined guard full-suite benchmark (seed 0, 7 streams, 7 cpu/eval fanout 2):**
  `buildchain/design_heldout_runs/full-suite-guard-refined-20261229/summary.json`
  (job `job-4dfc1906`, 792.1s wall, 0.919 stream occupancy): **14/24 pass,
  6 strict, 14 baseline-clean**, all failures baseline semantic; 16 audited,
  15 guard calls, 31 patches approved, 7 rejected (2 pre-check, 2 weakening,
  1 quote-evidence), 3/3 structural repair recoveries. Compared with prior
  unguarded seed 0 (`full-suite-decoupled-20261229`): 13/24 pass, 6 strict,
  13 baseline-clean, 713.5s wall. Guard overhead is ~79s (~11%) with more
  baseline-clean cases. Residual limitation: one guard-approved patch on H19
  introduced a baseline failure (verifier misread graph edge orientation) and
  H4 added a wrong sleep assertion to an already failing suite; H7/H21/H22/
  H16 were already baseline-failing before audit. This motivates stricter
  verifier reasoning checks for graph/sequence expected outputs.
- **Tests:** added regression coverage for resume fallback, explicit/selective
  thinking phase state, selective audit triggering, eval fan-out parity,
  failure classification, phase notification, and fail-closed audit patch
  guard approval/rejection/precheck/scope/disable behavior plus refined
  per-patch/quote/weakening/repair coverage, semantic-check merging,
  reasoning-budget guard calls, derivation validation, deterministic
  shape/bound/tautology checks, and revision completeness retry/recovery/
  unverified behavior.
