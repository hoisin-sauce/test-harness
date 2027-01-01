> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md`, `docs/CODE_QUALITY.md`, and `docs/HARNESS_MISTAKES.md`. This is a remediation plan derived from the tailoring audit; it is not the canonical operating rules.

# Tailoring Remediation Plan

## Execution Status (completed)

Workstreams 1.1–3 are implemented; Workstream 4 CPU/replay validation is green and A/B sweep is ready to resume.

- `harness/design/test_audit.py`: removed wrong-arity-lambda special case and fixture wording; generic raises-authority remains; tests updated.
- `harness/invariant/support/format_grammar.py` + `contract_words.py`: new generic closed-world format/structural-vocabulary parser; fixture phrase branches removed from `public_predicates.py`/`validation_grounding.py`.
- `harness/invariant/support/partition_templates.py` + `partition_checks.py`: removed hardcoded fan-in-2, unconditional mixed-sign cancellation, unconditional four-axis normalization list; obligations are clause-derived and only explicit structured/numeric obligations remain hard; fixed numeric category range matching (any below/at/above value) and mixed-type `_adjacent_pairs`.
- `public_validator.py`: explicit `False` feature flags actually disable phase-2 gates; suite-level gates remain suppressed for single-candidate precheck.
- `revision_guard_checks.py` / `parametrize_schema.py` / `audit_guard_helpers.py`: removed fail-open quote verification, tightened no-contract label unwrapping, tightened helper fallback.
- Guidance/prompts (`audit_grounding.py`, `branch_audit.py`, `semantic_defect_guidance.py`, `invariant/prompts.py`) rewritten to generic structural categories; semantic lookup rationale generalized and cutoff validated.
- Generic regression additions cover container predicate applicability, parameter-scope leakage, container vs element non-empty, numeric range categories, protocol/dynamic raises coverage, and multi-owner clause semantics.
- Verification: `tools/run_cpu_checks.py --with-invariants` **1366 passed**; quality ratchet clean; `verify_public_validation_false_flags.py` **69/0**; task lint ok; saved highvalue artifact replay now blocks only genuine defects/gaps (H3 contradictions, H4 retry boundary gap, H9 missing tuple outer negative, H17 missing method/constraints).

## Context

Three read-only subagents audited the recent post-highvalue-sweep harness additions for logic tailored to specific held-out evaluation cases. The audit found **no hardcoded task IDs, package names, or symbol names in production `harness/` code**, and `test_harness_purity.py`, `test_harness_generality.py`, and `test_oracle_free_hygiene.py` pass. However, several heuristics are shaped around observed evaluation-case wording or test patterns and must be made generic or removed before further A/B sweeps.

Current A/B treatment runs (`job-8e122d0d`, `job-1ade02d9`) were cancelled after encountering false blockers from these over-specific obligations. They should not be used as final A/B evidence until this plan is complete.

## Audit Findings to Address

| Priority | Finding | Evidence | Risk |
|---|---|---|---|
| P0 | Wrong-arity lambda rule in `test_audit.py` is shaped around one observed `pytest.raises` snippet and contains fixture-derived wording | `harness/design/test_audit.py:_arity_lambda_raises_sites`, `_contract_declares_arity_rejection`; message contains “raises declares non-callable only” | Rejects valid callable-parameter negative tests; encodes one observed fixture shape |
| P0 | Held-out contract phrase harvesting in predicate/grammar parsing | `harness/invariant/support/public_predicates.py`, `validation_grounding.py`: `nonzero-leading`, `integer part`, `hyphens at`, `positions N`, `exact strings`, exact `N dot-separated numeric components` parser, refusal phrase lists | Only observed fixture prose becomes modeled; paraphrases become warnings; risks tailoring |
| P0 | Partition templates impose fixture-shaped required witnesses unconditionally | `partition_templates.py` / `partition_checks.py`: `graph_order` hardcodes `fanin_min=2`; `aggregate_cancellation` hardcodes mixed-sign zero-sum; `relation_neighbor` hardcodes casefold/strip/Unicode/ASCII axes; fixed-format/threshold shapes | Blocks valid contracts that lack the selected fixture shape (already blocked H8/H13/H14/H15/H17/H18/H19/H1/H2 replays) |
| P1 | Fail-open/over-permissive helpers weaken generic guarantees | `validation_grounding.py` `with ...` fallback can model incidental trailing prose as whole-string grammar; `public_predicates._UNMODELED_CUE_RE` denylist is fail-open for unrecognized semantic words; `revision_guard_checks._quote_has_rule` is fail-open; `parametrize_schema.unwrap_label_tuple_rows` can unwrap without ids/contract evidence | False blocks or false acceptance depending on wording |
| P1 | Prompt/guidance checklists mirror observed failure taxonomy | `audit_grounding.py`, `branch_audit.py`, `semantic_defect_guidance.py` abstractly enumerate state/window repeats, delimiter truncation, status classes, etc. | Prompt-level tailoring risk; needs generic categories |
| P2 | Tests lock in fixture-shaped behavior or replay held-out phrases | `test_invariant_partition_templates.py` asserts exact four-axis list / `fanin_min==2` / mixed-sign shape; `test_invariant_preflight_grounding.py` copies H15/H14 phrasing/value; H2 fixture smoke tests in new integration tests | Tests prove fixture fit, not generality |
| P2 | Calibrated semantic lookup constant | `harness/design/semantic_lookup.py` `DEFAULT_MAX_DISTANCE=0.32` documented from held-out paraphrase calibration | Generic-looking threshold tuned to held-out distribution; review/recalibrate generically |

## Goal and Acceptance Criteria

Goal: all deterministic validation/audit/partition logic must derive obligations from generic public contract fields, public AST/observations, or explicit structured format/state semantics — never from the shape or vocabulary of a specific evaluation example.

Acceptance criteria:

1. No production harness logic special-cases a held-out wording, example value, callable shape, or witness shape unless that requirement is explicitly present in structured public contract/invariant data.
2. Renaming every module/symbol/parameter and paraphrasing public prose does not change behavior for equivalent generic contracts.
3. Unrelated generic clauses do not trigger fixture-shaped obligations (e.g., a generic “sums” clause does not require mixed-sign cancellation unless the contract states it; a generic “ordered pairs” clause does not require fan-in 2 unless stated; a generic string equality clause does not demand all four normalization axes unless stated).
4. Unmodeled or ambiguous prose yields advisory warnings, never invented hard blockers.
5. Existing CPU gates, false-positive audit, purity/generality/hygiene tests, ratchet, and task lint remain green.
6. Only after cleanup passes CPU validation may a fresh full A/B sweep be submitted through `gpuq`.

---

## Workstream 1 — Remove/Replace Over-Specific Heuristics (P0)

### 1.1 Remove wrong-arity lambda special case in `test_audit.py`

Files: `harness/design/test_audit.py`, `tools/test_test_audit.py`.

- Remove `_arity_lambda_raises_sites`, `_contract_declares_arity_rejection`, and the fixture-specific rejection message `(raises declares non-callable only)`.
- Rely on the existing generic raises-authority/validation-grounding path: verify that newly added `pytest.raises` rows violate an explicit public rejection predicate derived from the contract/invariant, not that a lambda appears in the block.
- Add a negative control test: a valid callable-argument test using `pytest.raises(SomeError)` around a call containing `lambda x: ...` must be accepted when the contract authorizes that error for a non-callable/other reason.
- Add a positive control: a newly added raises row with no public rejection authority still gets rejected/reviewed via generic authority checks.

### 1.2 Replace fixture-phrase grammar/validation parsing

Files: `harness/invariant/support/public_predicates.py`, `validation_grounding.py`, `predicate_scope.py`, tests.

- Remove exact held-out wording fragments from grammar cue/structural/class parsing:
  - `nonzero-leading`, `integer part`, `hyphens at`, `positions \d+`, `exact strings`, exact `0 or nonzero-leading digits` / `zero or more ... digits` regex branches, and exact rejection phrase sequences matching held-out contracts.
- Prefer structured contract grammar metadata when present (explicit regex/pattern/template fields, explicit token/component lists). If natural-language parsing is retained, implement a general grammar/character-class/token parser with a closed-world residual check:
  - after recognized constraints are consumed, any leftover non-structural words mark the domain **unmodeled/advisory**;
  - do not rely on a curated denylist to decide whether prose is modeled;
  - require parsed grammar to cover the complete descriptor/clause, not an incidental trailing `with ...` noun.
- Fix `validation_grounding.parse_grammar_from_text` `with ...` fallback so “a three-segment dot format with digits” is not modeled as `[0-9]+`; unsupported/partial prose returns `None`/unmodeled.
- Remove or regenerate tests copied from held-out phrasing:
  - replace `"three dot-separated numeric components"` and H14 refusal-vocabulary tests with neutral paraphrase/rename variants;
  - add paraphrase controls (e.g., “three numeric fields separated by dots”, “three parts joined by periods”, “canonical integer string with optional prefix”) and near-miss negative controls;
  - add a test that unrelated “format with digits” prose produces no fixed-format predicate/hard block.
- Re-run `tools/test_invariant_preflight_grounding.py`, `test_invariant_preflight_*`, false-positive regression suite.

### 1.3 Make partition templates clause-derived, not fixture-shape derived

Files: `harness/invariant/support/partition_templates.py`, `partition_checks.py`, `public_validator.py`, `case_obligations.py`, `case_coverage.py`, `test_sizing.py`, tests.

- Remove unconditional fixture-shaped requirements:
  - **graph_order:** remove hardcoded `fanin_min: 2` / “two converging predecessors” unless the public clause explicitly states convergence/branching/multiple predecessors. Base the obligation on a generic pair-ordering relation check (any acyclic pair graph with linked edge-order assertion) or keep advisory/off by default until a generic derivation is proven.
  - **aggregate_cancellation:** remove unconditional mixed-sign zero-sum requirement. Derive zero-sum/retention requirements only from explicit clause terms (e.g., stated negative/cancellation/retained-zero semantics); otherwise use generic non-empty/aggregation/result-shape obligation or advisory only.
  - **relation_neighbor:** derive boundary kinds from what the clause explicitly states (case-insensitive → casefold; trimming → strip; normalization → Unicode normalization; ASCII-only/non-ASCII rule → ASCII boundary). Do not require all four axes for generic equality/ordering/grouping clauses; restrict adjacency triggers to actual sequence adjacency semantics.
  - **fixed-format/threshold templates:** keep structural separator/boundary checks only when explicit structured format/bound/rules exist; avoid hard-blocking natural-language shape guesses. Keep transition/shape obligations advisory unless explicitly stated.
- Fix generic crash in `_adjacent_pairs` when mixed numeric/string or multi-character values are encountered; handle any string/number comparison safely and fail closed on non-relational types.
- Fix scope/type guards:
  - require collection/iterable descriptors for aggregate/graph parameters;
  - require numeric descriptors for numeric threshold obligations;
  - ensure parameter-scoped predicates from a multi-export invariant do not leak to unrelated parameters/exports.
- Gate phase-2 partition/negative/exercised gates conservatively while reworking:
  - explicit feature overrides must actually disable checks when set `False` (current `or suite_gate_context` logic can ignore disables);
  - consider defaulting new partition/grounding hard gates to advisory/opt-in until generic paraphrase/rename suites pass.
- Rewrite `test_invariant_partition_templates.py` and related integration tests:
  - remove assertions on exact four `boundary_kinds`, `fanin_min==2`, mixed-sign cancellation shape, or fixture-like format examples;
  - add renamed/paraphrased contracts and negative controls proving unrelated clauses do not trigger these obligations;
  - keep positive generic tests for explicit structured rules.

---

## Workstream 2 — Tighten Fail-Open / Generic Guarantees (P1)

1. **`public_predicates.py`:** replace the curated `_UNMODELED_CUE_RE` denylist with closed-world leftover detection; any unparseable semantic wording is advisory/unmodeled.
2. **`validation_grounding.py`:** ensure only fully grounded predicates can produce hard `ungrounded_exception_row` / `invented_invalid_input_bound`; partial/ambiguous prose yields warnings.
3. **`revision_guard_checks._quote_has_rule`:** do not mark rows as rule-verified based on generic long quotes containing words like `is/returns/true`; keep `unverified` unless a real formula/derivation/helper oracle matches, or require the full guard to verify.
4. **`parametrize_schema.unwrap_label_tuple_rows`:** only unwrap label tuples when literal ids match labels or explicit contract metadata proves tuple-shaped values are not expected; otherwise emit blocking schema diagnostic for model/static recovery rather than guessing.
5. **`semantic_lookup.py`:** review `DEFAULT_MAX_DISTANCE`; remove/document held-out calibration reference and validate against generic paraphrase controls or set a conservative generic cutoff.
6. **Prompts/guidance:** rewrite abstract fixture-derived failure-mode checklists in `audit_grounding.py`, `branch_audit.py`, `semantic_defect_guidance.py` into generic structural categories (state transitions/repeated operations; boundary/transform normalization; type/class partitions; contradictory branches) with no fixture-shaped examples.

---

## Workstream 3 — Generality Tests and Review Guardrails (P1/P2)

1. Update `tools/test_invariant_partition_templates.py`, `test_invariant_preflight_grounding.py`, and related integration tests to use neutral symbols/modules and multiple paraphrases; remove copied fixture phrases/values.
2. Add explicit anti-tailoring regression tests:
   - rename/package/symbol invariance;
   - paraphrase invariance for supported structured constraints;
   - no-trigger controls: generic equality/grouping clause must not require casefold/Unicode/ASCII axes; generic summing clause must not require mixed-sign cancellation; generic ordered-pairs clause must not require fan-in 2; scalar parameter must not trigger graph/aggregate obligations;
   - permissive prose (“format with digits”) must not become a whole-string grammar.
3. Decide whether new integration tests referencing `H2_discount_cents` should be rewritten with synthetic case objects; keep fixture replay tests clearly separate from core generality tests.
4. Extend `tools/test_harness_generality.py` and/or hygiene checks with anti-tailoring assertions where safe:
   - forbid newly harvested fixture phrase fragments in `harness/` (use neutral/generic assertions, avoiding copying fixture words into new production code);
   - add a test that scans prompt/guidance modules for held-out fixture vocabulary from the existing vocabulary manifest.
5. Update `docs/CODE_QUALITY.md`/`docs/HARNESS_MISTAKES.md` workflow notes after remediation (plan below) and record the audit lesson: a heuristic gated by generic keywords can still be tailored through its required witness shape or exact phrase list.

---

## Workstream 4 — Revalidate and Resume A/B (P2)

1. Run mandatory CPU gates after code cleanup:
   - `tools/run_cpu_checks.py --with-invariants`
   - `tools/run_cpu_checks.py`
   - `tools/test_harness_purity.py`, `test_harness_generality.py`, `test_oracle_free_hygiene.py`
   - `quality_ratchet.check_ratchet()`
   - `harness/runner/task_lint.py`
   - public false-positive audit (`buildchain/verify_public_validation_false_flags.py`, maintain 69/0)
2. Read-only replay new validation/gates over saved high-value generated tests; inspect every remaining `BLOCK` for generic soundness; no fixture-shaped blockers should remain.
3. Ensure no held-out fixture files were modified.
4. Submit fresh A/B sweep via `gpuq` only after CPU/replay pass. Compare against `full-suite-highvalue-20261231` using pass/strict/mutation/failure origin/audit-introduced failures/leakage/wall time. Abort/retest if new hard gates cause unexplained static failures.

---

## Suggested Execution Order and Ownership

| Step | Work | Files (primary) | Exit criterion |
|---|---|---|---|
| 0 | Remove lambda special case + fixture message; add controls | `harness/design/test_audit.py`, `tools/test_test_audit.py` | Tests pass; no fixture wording in harness |
| 1 | Rework grammar/grounding parsing to closed-world/structured | `public_predicates.py`, `validation_grounding.py`, new tests | Paraphrase/rename tests pass; no hard block on unmodeled prose |
| 2 | Rework/relax partition templates and gates | `partition_templates.py`, `partition_checks.py`, `public_validator.py`, `case_obligations.py`, `case_coverage.py`, `test_sizing.py`, tests | Generic contracts not blocked by fixture-shaped witnesses |
| 3 | Tighten fail-open helpers + prompts | `revision_guard_checks.py`, `parametrize_schema.py`, prompts/guidance | No fail-open regressions; generic guidance only |
| 4 | Full CPU gates + replay saved artifacts | tests + all gates | 100% green, no false fixture blockers |
| 5 | Fresh `gpuq` A/B sweep | `buildchain/bench_full_suite_parallel.py` via GPU job | Valid A/B report against highvalue baseline |

Ownership rule: use disjoint file ownership per subagent or main-agent sequential integration; do not edit shared files concurrently; run targeted tests after each step and full CPU gates before GPU submission.

## Anti-Tailoring Rule to Add to `AGENTS.md`

Add under the required quality bar / operating rules:

> **Never introduce fixes tailored to the shape of a specific evaluation example.** Generic harness changes must derive obligations, predicates, partitions, prompts, and witnesses from explicit public contract fields, AST/semantic structure, or general mathematical/programming properties. Do not hardcode held-out IDs, package/symbol names, fixture wording, sample values, observed test snippets, or required witness shapes/counts (e.g. a specific graph fan-in, normalization-axis list, cancellation shape, separator pattern, or lambda/raises snippet) unless that exact requirement is stated by the public contract/structured rule. Treat unparseable or ambiguous prose as advisory/unmodeled rather than inventing a hard blocker. Every new heuristic needs rename/paraphrase invariance tests and negative controls proving unrelated generic clauses do not trigger it; audit PRs for fixture-shaped tailoring before running A/B sweeps.

Also note: paid model API policy and shared GPU scheduling rules remain in the user-level `AGENTS.md` and must be followed for any A/B sweep execution.
