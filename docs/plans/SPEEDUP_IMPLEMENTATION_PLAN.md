> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel runs. This page is an implementation plan/evidence note, not the canonical onboarding or operating rules.

# Full-Sweep Speedup Implementation Plan

## Evidence and Cost Model

Completed sweeps show the benchmark is **GPU decode-bound**:

- `wall_s ≈ total decode tokens / 120–131 tok/s`; 10k fewer decode
  tokens ≈ 75–83s wall.
- Prompt eval is only ~6–8% of GPU busy time; prompt trimming alone cannot
  move wall time much.
- GPU stream occupancy is ~0.91–0.93; 7 streams are active ~83% of the span,
  with ~7–9% idle/tail capacity.
- CPU validation per full sweep is only ~5–6s total; pytest/mutation/coverage
  subprocess CPU is ~700s cumulatively but mostly concurrent, with realistic
  wall gain from batching only ~1–2% (~25–30s tail).

Main stage costs in `full-suite-speedup-branch-20261231` (summed case time):

- Semantic audit: 18,227s (38.3%)
- Generation incl. failed recovery: 19,841s (41.7%)
  - 27 extra recovery attempts; `missing_branch_obligation` 27 diagnostics,
    `missing_case_obligation` 28, `missing_test_metadata` 8
  - Extra attempts consumed 40% of generation predicted tokens and 67% of
    generation prompt tokens
- Guard: 6,473s (13.6%)
- Audit/finding selection: 1,847s (3.9%)
- Revision/completeness: ~984s (2.1%)
- Evaluation tail: small (~1% wall)

Posthelper comparison: 38m 06s, 12 extra attempts; speedup-branch 46m 54s,
27 extra attempts, wall +22.7%. The highest-leverage changes are:
1. fair GPU scheduling,
2. removing coverage/branch-obligation recovery loops,
3. narrowing semantic pass 2,
4. reducing guard model work,
5. moving logic-verifier sidecar calls off the shared queue,
6. low-risk prompt/CPU caching cleanup.

All changes must remain generic/public-only: no held-out IDs, fixture terms,
package/symbol names, or domain-shaped rules in `harness/`; no fixture changes.

## Non-Goals

- No task-specific checks or fixture edits.
- No quality threshold changes or mutation scoring changes.
- No default-on logic verifier / model sidecar calls.
- No weakening of deterministic public validation or guard safety.
- No change to held-out behavior or benchmark grading beyond speed.

## Workstream 1: Fair FIFO GPU Stream Limiter (Lowest Risk)

### Current problem

`GpuLimiter` in `buildchain/bench_full_suite_parallel.py` uses
`threading.BoundedSemaphore`, which allows barging. In posthelper, one case's
first generation request waited ~1,602s and became the makespan tail; another
waited ~856s. Fast requests can repeatedly overtake older ones.

### Implementation

1. Replace semaphore with a FIFO ticket/condition queue:
   - maintain `deque` of waiters or use a `Condition` with ticket order;
   - strictly grant slots in submission order;
   - preserve existing `streams` cap, `busy_s`, `wait_s`, `requests`,
     `peak_active` metrics;
   - release in `finally`; wake waiters on release;
   - support optional timeout/cancellation safely.
2. Keep behavior identical when stream slots are available.
3. Add CPU-only threading tests (fake work, no GPU):
   - waiter order is FIFO;
   - max concurrency never exceeds cap;
   - no lost wakeups/release under exceptions;
   - metrics monotonic and correct;
   - fairness on bursty release.

### Acceptance

- No change in case outputs or generated tests.
- Occupancy/tail improves or stays equal; starvation wait drops.
- No model/GPU calls in tests.

## Workstream 2: Eliminate Coverage/Branch-Obligation Recovery Loops

### Current problem

Static validation flags missing metadata IDs after generation. Case cards
truncate required IDs in some cases, and branch obligations use long IDs the
model fails to cite. Recovery then spends full generation calls copying IDs
into `covers`/`intent`, and fresh fallback may regenerate the whole suite.
In speedup-branch: 23/27 extra calls were coverage-obligation driven;
`missing_branch_obligation` 27 times; prompt tokens +57%.

### Implementation

1. **Never hide required obligation IDs**
   - In `case_obligations.py::render_case_matrix` and
     `invariant_contract.py`/`branch_isolation.py` renderers, ensure every
     validator-blocking obligation ID is present in the generated prompt.
   - Prefer compact IDs (short deterministic IDs with stable suffix/hash) and
     a compact “required IDs manifest” section at the end of the user prompt.
   - Truncate optional hint prose instead of required IDs; add tests with many
     obligations verifying no blocking ID is omitted.
2. **Unify branch/case ID mapping**
   - Ensure statement branch IDs (`I1:branch:N`) and case branch obligations
     map deterministically; expose the exact IDs the validator checks.
   - Preserve generic metadata mapping from `covers`/`intent`; do not require
     duplicate aliases.
3. **Make recovery targeted for coverage-only blockers**
   - In `static_recovery.py`, classify coverage-only blockers separately.
     - For coverage-only recovery, send a small targeted prompt with existing
       test names and missing IDs/excerpts instead of replaying the full
       generation prompt.
     - Skip fresh full-suite fallback when only coverage-severity blockers
       remain (final gate already can downgrade coverage-only blockers to
       warnings).
     - Cap coverage-only recovery to a single patch attempt by default;
       expose env override for strict completeness.
   - Preserve complete failure behavior for real semantic/contract blockers.
4. **Optional deterministic auto-link (guarded)**
   - Only if metadata is absent, auto-map an obligation only when a unique
     existing test's intent/name/target unambiguously matches the public
     branch clause; otherwise keep blocking/unknown. Prefer visible IDs over
     guessing.
5. **Recovery message integrity**
   - Replace blind `raw_reply[:6000]` truncation with compact serialized
     `{"tests":[...]}` when parseable; never cut JSON mid-object. Include
     diagnostic line/excerpt IDs.
   - Normalize retry signatures by rule + obligation id/family where possible
     so repatch loops stop early.

### Tests

- Case card includes every validator-required branch/case ID; compact ID
  consistency between deriver/matcher/card.
- Coverage-only blockers: no fresh fallback, targeted single retry; semantic
  blocker still gets full recovery path.
- Recovery message is valid JSON/parseable for long replies.
- Neutral synthetic tests only.

### Acceptance

- Extra recovery attempts drop materially toward posthelper level (~12 or
  fewer); `missing_branch_obligation` / `missing_test_metadata` no longer
  drive repeated generation calls.
- No increase in static assertions about missing real behavior; pass/strict
  not worse.

## Workstream 3: Narrow Semantic Pass-2 Triggers

### Current problem

Adaptive pass 2 ran in 19/23 cases; `coverage_gap` was in 17/19 triggers.
5 cases triggered only by coverage gap (or +unresolved) had zero findings in
both passes; some had `checked == expected` and only malformed status/coverage
reporting caused the gap. Semantic audit is ~38% of summed case time.

### Implementation

1. Add a conservative default policy (e.g.
   `DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC_PASS2=adaptive` upgraded semantics or a
   new value `adaptive_v2`, retaining old `adaptive`/`always`/`never` for
   rollback):
   - Always run pass 2 on:
     - pass-1 parse failure/error;
     - contradiction assertions or kept findings;
     - genuine assertion coverage gaps where the model verified fewer
       assertions than the AST inventory AND there are unverified tests.
   - Do **not** trigger pass 2 solely because:
     - checked >= expected and only status/metadata labels looked malformed;
     - coverage_gap is present when pass 1 produced no findings and all
       assertion counts are complete (unless a high-risk test is explicitly
       unverified/uncertain).
   - Treat `semantic_findings` as a trigger only when findings are kept or when
     tests remain unverified; avoid rerunning whole suite just for duplicate
     finding/reporting noise.
2. Fix parametrize-aware assertion inventory/status reconciliation so valid
   per-row/aggregate reports don't appear as gaps.
3. If coverage verification is still desired, support targeted pass-2 prompt
   containing only unverified/high-risk tests (instead of full suite) behind an
   env option; do not add a new unconditional model call by default.
4. Add metadata `semantic_pass2_trigger_detail` (which tests/assertions caused
   gap) for diagnostics and future tuning.

### Tests

- Clean verified pass 1 -> pass 2 skipped.
- checked==expected with status/metadata noise -> no pass 2 (or targeted only
  if configured).
- true unverified/missing assertions -> pass 2 runs.
- contradiction/findings -> pass 2 runs.
- legacy `always`/`never`/fixed pass behavior unchanged.

### Acceptance

- Pass-2 calls drop materially (target half or fewer on clean-covered cases)
  while any changed outcomes are reviewed; no pass/strict regression on
  comparison sweep.

## Workstream 4: Guard Cost Reduction

### Current problem

Guard cost 6,473s summed (13.6%) across 15 calls; measured 132–308s per LLM
verdict. Precheck already rejects many candidates; 21–34 full guard calls
still generated long derivation-heavy JSON.

### Implementation

1. **Deterministic precheck parity**
   - Make `_precheck_candidate` run the same suite-level static checks as
     post-audit static validation where applicable (sizing/conformance/
     pytest-static as appropriate), or call a shared cached validation helper.
   - Cache original-code blocker sets per test name once per audit, not twice
     per candidate.
2. **No-op/duplicate deterministic rejection**
   - Reject patches whose normalized AST/code equals original or an earlier
     candidate before guard call; record deterministic reject path.
   - Deduplicate identical candidate patches by normalized code hash.
3. **Compact, candidate-focused guard payload**
   - Pass only findings relevant to candidate test names to guard prompt.
   - Use compact JSON separators (no `indent=1`) for candidate/finding payloads.
   - Keep full public spec/contract context needed for quotes.
4. **Guard budget/tiered derivation (configurable, conservative default)**
   - Keep strict full guard for removals, weakened checks, and semantic
     changes requiring new expectations.
   - Add env/config for lower guard reasoning budget for preverified additive
     changes; measure A/B before lowering default.
   - Do not bypass guard on uncertainty; fail closed.

### Tests

- Exact no-op and duplicate candidates rejected without guard model call.
- Precheck parity rejects candidates that post-audit static validation would
  reject (same synthetic contract/test cases).
- Guard prompt contains only relevant findings and valid compact JSON.
- Behavioral-change/removal still full guard.

### Acceptance

- Guard model calls/time reduce on comparison sweep, with same approve/reject
  outcomes for substantive patches; no pass/strict regression.

## Workstream 5: Logic-Verifier Sidecar Off Shared Critical Path

### Current problem (only when explicitly enabled)

Warn run added 207 GPU requests, 45 timeouts, huge limiter waits, one warning,
zero blocking; it competed with generation/audit in the shared limiter.
Default-off behavior is correct and should remain default off.

### Implementation

1. Keep default `off` and no provider calls.
2. When enabled for calibration:
   - batch multiple segments into one provider request where possible (request
     per test/invariant rather than per segment where schema allows), or
   - defer sidecar scoring until after primary case grading/evaluation (or
     use a separate bounded phase/window), so it does not occupy the generation
     limiter with short requests that time out behind long generations;
   - enforce existing segment/token/timeout budgets, provider-scoped cache
     keys, and fail-open behavior.
3. Benchmark wrapper-only change or explicit orchestration hook; do not alter
   default sweep behavior.

### Tests

- Default off still zero calls.
- Batched/deferred fake-provider tests: correct aggregation, no blocking in
  warn mode, budget enforced.
- Timeout/error behavior remains fail-open.

### Acceptance

- Warn mode sidecar no longer extends sweep wall significantly; no blocking
  behavior changes; default off unchanged.

## Workstream 6: Low-Risk Prompt and CPU Cleanup (Secondary)

### Prompt/output trimming

- Remove duplicate contract representation in generation prompts where the
  API/obligation card already carries all binding fields; do not omit any
  validator-required field or ID.
- Deduplicate semantic lens instructions/reminders; use compact JSON encoding
  in guard/revision/audit messages; keep required public quotes/spec text.
- Reduce semantic output schema verbosity: compact coverage/status for
  consistent assertions; full trace/counterexample only for contradictions/
  uncertain findings. Update parser/tests and preserve contradiction recall.
- Move invariant-specific instructions after shared public context to improve
  prompt cache prefix reuse where safe.

### CPU caches / parser reuse

- Cache parsed `(tree, parent_map, module constants)` by code hash within a
  validation invocation (or bounded LRU) instead of reparsing ~74 times/test.
- Remove `copy.deepcopy` in `test_sizing._canonical_dump`; use a pure
  canonicalization or second parse; skip alpha template for singleton groups.
- Cache contract analyses (`container_schema`, obligation extraction,
  normalized contract/index) per contract key within a validator invocation.
- Reuse static validation results between static recovery and final public
  validation; avoid duplicate `local_attribute_problems` call from
  `ast_problems`; cache original candidate blockers in audit precheck.
- Optional evaluation batching (not primary): batch all good tests per mutant
  invocation / one coverage run, or persistent pytest worker; only pursue if
  tail wall is observed as material.

### Acceptance

- No prompt information loss for validator-required fields/IDs.
- CPU profile/test timings improve; all existing tests and false-positive
  audit unchanged.
- No change to model call count unintentionally.

## Phased Rollout and A/B Validation

### Phase 1 (lowest risk, implement first)

1. Fair FIFO GPU limiter + tests.
2. Prompt/cache/parser cleanup with no semantic changes.
3. Run CPU gates/ratchet; optional microbenchmark.

### Phase 2 (largest expected gain)

1. Visible compact obligation manifest + coverage-only recovery targeting/cap
   + no coverage-only fresh fallback; recovery message integrity.
2. Run targeted tests + full CPU suite + 69/0 false-positive audit.
3. Fresh full sweep A/B; compare:
   - wall, decode tokens, prompt tokens,
   - extra recovery attempts/recovery drivers,
   - pass/strict/mutation failures,
   - audit findings/guard metrics.
   Target: recovery attempts approach <=12, wall reduced by 10%+, no
   pass/strict regression.

### Phase 3 (semantic/guard tuning)

1. Narrow pass-2 coverage_gap triggers (new mode/rollback).
2. Guard deterministic parity/no-op rejection/compact payload; optional
   conservative reasoning budget.
3. Sweep A/B; keep only changes with no pass/strict regression and measurable
   time/call reduction.

### Phase 4 (optional/enabled-only)

1. Logic verifier batching/deferral for warn calibration.
2. Semantic output schema compaction/prompt dedupe; measure finding recall.
3. Pytest/mutation batching only if tail still material.

## Required Gates for Every Phase

- `tools/run_cpu_checks.py --with-invariants` green.
- `buildchain/verify_public_validation_false_flags.py` remains 69/0.
- `harness.quality_ratchet.check_ratchet()` green; frozen module line caps
  preserved (`prompts.py <=1027`, `test_audit.py <=2946`, etc.).
- Purity/generality/oracle-free hygiene/onboarding docs tests green.
- Held-out fixtures unmodified (no public-rule enrichment or manifest edits).
- Benchmark logic-verifier default remains off/no calls.

## Final Acceptance Criteria

- No held-out fixture/task-specific logic added; all changes generic.
- Fair limiter removes starvation/tail gaps without quality effect.
- Coverage/branch obligations no longer cause repeated/fresh recovery calls;
  extra recovery attempts and prompt tokens drop materially.
- Semantic pass-2 calls drop on clean/coverage-noise cases while preserving
  real contradiction/high-risk coverage.
- Guard time/calls drop without weakening substantive patch checks.
- Full CPU gates, 69/0 audit, ratchet, and onboarding docs stay green.
- Comparison sweeps demonstrate measurable wall-clock savings with no
  pass/strict regression and zero audit-introduced baseline failures.

## Implementation Status (2026-12-31)

Implemented generically:

- `buildchain/fair_stream_limiter.py` + `GpuLimiter` integration: FIFO ticket
  queue, no barging, exception-safe release, metrics preserved.
- `buildchain/bench_full_suite_parallel_logic_verifier.py`: deferred sidecar
  execution outside validation critical path for opt-in verifier runs.
- `case_obligations.py` / `invariant_contract.py` / `branch_isolation.py`:
  required obligation/branch IDs always visible via compact required-ID
  manifests; optional prose truncated first.
- `test_sizing.py` / `case_coverage.py` / `static_recovery.py`: coverage
  severity tags, targeted compact coverage-only recovery, one-round default
  cap, no fresh fallback for coverage-only blockers, parseable compact
  assistant recovery context, normalized retry signatures.
- `audit_speedups.py` / `audit_guard_helpers.py` / `test_audit.py`: default
  `adaptive_v2` pass-2 policy skipping status/metadata-only coverage noise,
  optional targeted pass 2, deterministic no-op/duplicate candidate rejection,
  cached original blocker checks, candidate-focused compact guard payloads,
  opt-in low-budget path for preverified additive patches.
- `buildchain/design_heldout_bench.py`: coverage-only sizing blockers routed
  through coverage-warning fallback consistently.
- New neutral tests registered, including `test_fair_stream_limiter.py`;
  targeted recovery/guard/limiter/bench suites passed.
- Full verification after implementation: `run_cpu_checks.py
  --with-invariants` **1164 passed**, public false-positive audit **69/0**,
  quality ratchet green with zero violations/line violations; held-out
  fixtures remain unmodified. A fresh full sweep on this final tree is still
  needed to measure wall/quality improvement (the prior post-audit sweep did
  not include these speedup-plan changes).
