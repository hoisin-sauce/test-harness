> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md`, `docs/CODE_QUALITY.md`, and `docs/HARNESS_MISTAKES.md`. This is an evaluation-design analysis/remediation plan, not the canonical operating rules.

# H-Task Evaluation Expansion Plan: Demanding Higher-Quality Generated Tests

## Execution Status (implemented)

P0 evaluation infrastructure and fixture expansions are implemented, verified, and integrated additively; legacy `pass`/`strict_pass`/`mutation_score` semantics are preserved by default.

- **Fixture expansion totals:** **695 gold mutants** across all 24 cases, all **695/695 applied**, **695/695 syntax-ok**, and fixture agents verified gold tests catch all expanded mutants with baseline strict 1.0. Per-case new counts: H1–H7 = 15/22/18/25/32/23/23; H8–H12 = 22/22/23/20/27; H13–H16 = 37/42/28/32; H17–H20 = 44/41/33/32; H21–H24 = 33/37/35/29.
- **Broken mutants fixed:** H10 M02 and H11 M07/M11 literal-backslash-n edits replaced with real newlines; H11 immutability/drop-final enforcement restored. H20 overlapping mutant deduplicated. H19 self-edge rejection now behaviorally graded.
- **Freeze/vocab manifests updated:** `buildchain/design_heldout_freeze.json` regenerated for all 24 cases; `buildchain/design_heldout_vocab.json` synced with all new gold test names and 327 new mutant descriptions. `tests/test_design_heldout_freeze.py` and `test_oracle_free_hygiene.py` pass.
- **Generic quality/evaluation modules added:** `mutant_outcomes.py`, `quality_metrics.py`, `quality_scorecard.py` (Q0–Q3 additive tiers), `coverage_arcs.py` (body-line/branch/arc coverage & target union), `suite_checks.py` (combined/reversed/repeat isolation, first-fail flake rerun, executed assertion metrics), `gold_fixture_audit.py` (defined/applied/syntax/valid/caught fixture self-audit), plus extended `invariant_source_mutants.py` / `source_mutant_operators.py` with `mutation_class` tags and return/error/state/order/alias/validation/boundary operators.
- **Runtime pipeline integration:** `execution.py` now records bounded rich mutant outcomes, clean outcome summaries, kill-matrix/diversity metrics, additive body/branch coverage fields, target union support, and optional env-gated suite checks while keeping legacy fields/verdicts identical. `design_heldout_bench.py` attaches additive `quality_scorecard`, execution quality summaries, public-validation static quality profiles, and preserves mutation summaries; `summarize_report` and `bench_full_suite_parallel._metrics` add clean/quality/coverage/kill-diversity row/summary fields without removing/renaming legacy metrics.
- **CPU verification:** `tools/run_cpu_checks.py --with-invariants` **1427 passed**; quality ratchet clean; `task_lint.py` ok; fixture apply/compile audit **695/695** with zero fixture errors; prior fixture controls/clarification/hardening/leakage/freeze/hygiene suites green.
- **Not yet done / optional next:** commit/label evaluation-expansion snapshot before a fresh GPU A/B sweep; run report-only quality-tier sweep to inspect Q0–Q3 distributions and runtime overhead; implement optional Q2/Q3 gates beyond report-only defaults if desired; consider deeper runtime trace arcs and integrating `suite_checks` env gate into standard sweeps.

## Scope and Method

Four read-only subagents audited all 24 held-out H tasks and the cross-cutting grading system:

- H1–H8 task definitions, gold implementations, gold tests, gold mutations
- H9–H16 task definitions, gold implementations, gold tests, gold mutations
- H17–H24 task definitions, gold implementations, gold tests, gold mutations
- Cross-cutting scoring pipeline: `buildchain/design_heldout_bench.py`, `harness/invariant/execution.py`, `design_heldout_gold_data.py`, `design_heldout_freeze.py`, related harness validators, and recent sweep summaries

Subagents ran only CPU/read-only probes in temporary workspaces. No repository files or held-out fixtures were modified. Held-out fixtures are frozen by `design_heldout_freeze.py`; any future fixture changes require an intentional manifest/version update.

## Executive Summary

The current evaluation is internally clean — gold tests kill all 364 current gold mutants — but it is **too permissive as a test-quality benchmark**. Across many tasks, a single short literal test function with one example per rule can achieve `strict` (`mutation_score = 1.0`), and shallow/visible-probe-level suites can pass the default non-strict threshold (`0.5`).

Main systemic reasons:

1. **Single aggregate mutation score over a small hand-curated mutant set** (`8–22` mutants/case; default pass `0.5`, strict `1.0`). A suite killing 3/3 referenced mutants is treated like one killing 22/22.
2. **Line-only, nearly vacuous coverage gate**: `min_coverage = 0.0`; `execution_ok` only requires `target_reached = any(covered > 0)`. Importing a module/function can reach a target line.
3. **Multi-module blind spots**: coverage targets and primary invariant targets omit secondary modules (`schedpkg/slots.py`, `tokenpkg/freq.py`, `ledgerpkg/accounts.py`); suites can skip those modules entirely and still pass.
4. **Broken/invalid mutants silently shrink the denominator**: H10 M01 and H11 M06/M10 contain literal `\n` edits and are excluded; H11 immutability/drop-final enforcement is effectively ungraded. Timeout/infra mutant runs can also count as `fail`/caught.
5. **Mutation class skew**: validation-heavy sets let error-only or dominant-class suites pass; e.g. H20 error-only (`0.55`) and H23 error-only (`0.524`) pass without positive output assertions. Visible probes alone pass on H22 (`0.70`), H24 (`0.75`), and visible-only passes on H10 (`0.70`), H11 (`0.667`), H12 (`0.636`).
6. **No gating for assertion strength/diversity**: weak-assertion, literal-only, relational-missing, and tautological assertions are warnings or unchecked; one linked assertion per clause/metadata can satisfy structural gates.
7. **No behavioral requirements for property/metamorphic tests, negative polarity, boundary partitions, state isolation, order independence, or multi-instantiation**: only count-level `all_invariants_tested` and aggregate mutation ratio are scored.
8. **Suite isolation/determinism is shallow**: each test runs alone; no combined-suite/reverse-order/repeat run; only one immediate rerun detects flakiness; first-fail tests are never rerun.
9. **Per-invariant attribution is absent**: one invariant's tests can kill all mutants while another invariant's tests are trivial; `all_invariants_tested` is just `n_tests > 0`.
10. **Clause/rubric side is largely lexical** for behavioral/computation/state obligations; keyword-stuffed invariants can satisfy many clause checks without quality enforcement.

## Empirical Weak-Suite Evidence

Examples from subagent CPU probes (using the real gold implementations/mutants and `validate_one`):

- A single minimal test function (no property matrices, no broad partitions) achieved **strict 1.0** on all H1–H8 tasks; shallow single-function suites also achieved strict 1.0 on H9, H10, H11, H14, H15, H16, and were within 1–2 easily added examples on H12/H13/H17–H24.
- Visible probe score alone:
  - H3 `0.556`, H4 `0.200`, H5 `0.316`, H6 `0.385`, H7 `0.667`, H8 `0.636` (default threshold 0.5 already exceeded on H7/H8; H1/H2 low).
  - H10 `0.700`, H11 `0.667`, H12 `0.636` — top 0.5 threshold.
  - H20 `0.350`, H21 `0.474`, H22 `0.700`, H24 `0.750` — H22/H24 pass from visible probe alone.
- Error-only suite (only invalid-input/raises checks, no positive output assertions):
  - H20 `0.550` pass, H23 `0.524` pass; H17 `0.318`, H18 `0.476` (near threshold), H19 `0.250`, H21 `0.316`, H22 `0.100`, H24 `0.125`.
- Partial-export suites:
  - H18 `timeparse_only = 0.667` pass while skipping `overlap_minutes`/`slots.py` entirely.
  - H22 `tokenize_only = 0.650` pass while skipping `token_counts`/`freq.py`.
  - H21 `append+recent_only = 0.579` pass while skipping `count`/`clear`.
- Gold-test score was 1.0 on all 24 cases, with 1.0 coverage on measured primary target files, confirming current fixtures are self-consistent but narrow.

## Fixture Defects / Gaps Found

Fix these before treating current mutation scores as meaningful:

1. **Broken mutant edits due literal `\n`**:
   - `design_heldout_extra_cases.py` H10 M01 (`find` contains `\\n` instead of newline); effective 10/11 mutants.
   - H11 M06 (input reverse/mutate) and M10 (drop final item) `replace` strings contain literal `\\n`; effective 9/11 mutants. Immutability/drop-final behavior is effectively ungraded.
2. **Coverage/target omissions**:
   - H14 primary target/coverage does not include `ledgerpkg/accounts.py`.
   - H18 does not measure `schedpkg/slots.py`.
   - H22 does not measure `tokenpkg/freq.py`.
   - Combined invariant target uses `norm_invs[0].target` only.
3. **Brittle or unspecified gold tests**:
   - H1 asserts `.capacity` attribute not specified by contract.
   - H4 gold tests import private `_FakeResp` and assert unspecified `str(SourceError)` status-code substrings; misses 3xx in one block, default no-op sleep, constants API checks.
   - H23 property matrix checks `isinstance(part, int)` but not `not isinstance(part, bool)` on boundary dates.
   - H24 contains tautological-looking `assert got == fnv1a32(text)` in a matrix; Unicode oracle duplicates reference; no independent literal Unicode vectors.
4. **Missing mutation classes / imbalance by task** (details below).
5. **Spec ambiguities** that weaken fair grading (details below).

## Per-Task Evaluation Gap Summary

| Task | Defined mutants | Weak-suite exposure | High-value gaps to add |
|---|---:|---|---|
| H1 `RecentWindow` | 8 | Shallow strict yes; visible 0.25 | Negative-only capacity acceptance, capacity<2 / capacity=1 eviction, remove/alter type checks, wrong exception type, `items` alias/reverse/empty sentinel, push returns non-None, multi-instance state isolation |
| H2 `discount_cents` | 10 | Shallow strict yes; visible 0.20 | Negative percent/minimum acceptance, generic non-int checks, ValueError→TypeError per branch, default minimum mutation, keyword-only `*` removal, percent=0 ignoring minimum, formula variant `cents*(100-percent)//100`, float return |
| H3 `slugify` | 9 | Shallow strict yes; visible 0.56 | Negative-only max_len, float/str max_len, wrong exception type, default max_len mutation, exact-length boundary, truncate one char too long, empty/punctuation sentinel, Unicode vs ASCII alnum, lower vs casefold after clarification |
| H4 `get_with_retries` | 10 | Shallow strict yes; visible 0.20 | Constants values/types/members, default retries/sleep, retries+2 attempts, URL forwarding, sleep after terminal attempt, response identity/copy, SourceError base, keyword-only signature, retries=0, extra non-retryable status boundaries |
| H5 `WindowLimiter` | 19 | Shallow strict yes; visible 0.32 | Clock callable/error-type validation, negative-only/limit/window bounds, clock caching/multiple calls, denied quota decrement, cross-key/new-window interactions, boundary float/ceil/round variants, non-bool return |
| H6 `merge_intervals` | 13 | Shallow strict yes; visible 0.39 | Gap-by-1 non-merge, reject point intervals, wrong exceptions per validation branch, accept set/generator, in-place mutation/return alias identity, outer tuple return, duplicate append/dropped empty, nested-pair mutation |
| H7 `brackets_balanced` | 12 | Shallow strict yes; visible 0.67 | Curly-brace-specific mutants, ignore non-bracket chars, empty/no-bracket false, non-bool return, count-only/depth-only wrong algorithms, order-sensitive mismatch mutants, more nesting-length coverage |
| H8 `encode_runs` | 11 | Shallow strict yes; visible 0.64 | Sort output alphabetically, global non-adjacent count merge, lowercase stored chars, tuple return, skip first/single-run boundary, cumulative/wrong count, leading-vs-trailing whitespace, non-str/Unicode behavior |
| H9 `transpose_matrix` | 11 | Shallow strict yes; visible 0.45 | Inner-row tuple acceptance, wrong exceptions for row/ragged, output row aliasing/reuse, return input copy, drop first row/column, transpose-once/square identity variants, deep/shallow copy semantics |
| H10 `luhn_valid` | 11 (10 effective) | Shallow strict yes; visible 0.70 | Fix M01; remove `isinstance(str)` guard, Unicode digit acceptance (`isdigit`/`int`), digit-loop wrong exception, threshold `>9` variants, bool/truthy return, length/leading-zero/parity breadth, check both even/odd lengths |
| H11 `split_evenly` | 11 (9 effective) | Shallow strict yes; visible 0.667 | Fix M06/M10; wrong exceptions for items/groups, negative groups, `divmod` base/extra swap, groups>n, outer list type, remainder-zero distribution; restore immutability and drop-final enforcement |
| H12 `edit_distance` | 11 | Shallow 0.909; visible 0.636 | One-sided argument validation, substitution cost=2, Damerau transposition discrimination, symmetry-breaking, exact-int/not-bool return, DP `prev=cur`/skip-last/skip-first, deletion/insertion-dominant partition forcing |
| H13 `parking_lot` | 18 | Shallow 0.944; visible 0.444 | Multi-instance/shared-state mutation, rejected-op leaves state unchanged, capacity negative/float/string, bool/whitespace plate, duplicate-before-full isolated mutant, capacity=1 sequence, `plates` non-list/iterator, available type/value, interleaved multi-lot sequence |
| H14 `ledger_totals` | 20 | Shallow strict yes; visible 0.300 | 8-char valid / 9-char boundary mutants, strip-one-side/uppercase-order, wrong exceptions per branch, tuple-of-tuples valid input, non-list pair item, empty return None, negative-total retention, zero-vs-duplicate-zero, nested mutation, output value/key type; measure `accounts.py` coverage |
| H15 `parse_version` | 13 | Shallow strict yes; visible 0.385 | Wrong exceptions for count/digits/leading-zero/empty/whitespace, accept 2 components, trailing extra empty, sign/underscore acceptance, major/minor swap/rotate, per-component strip, no-max-length explicit, bool/int return boundary |
| H16 `to_base` | 18 | Shallow strict yes; visible 0.389 | Base >37 / base=1 acceptance, separate n/base bool mutants, C–Z/shifted digit table mutations, return non-str, zero across all bases, loop termination, non-palindromic reversal, negative-n handling, high-base/large-value behavior |
| H17 `ShoppingCart` | 22 | Shallow 0.591; visible 0.273 | Delete/skip `_check_sku` in add/remove, whitespace-only sku, inversion of existing-sku branch, merge/delete return `0`/wrong value, items sorted wrong/alias, tuple element types, total float/bool, constructor args, str-subclass, remove branch/equality variants |
| H18 `sched_time_slots` | 21 | Shallow 0.762; visible 0.333 | Swap other slot args (a_start/a_end/b_end), overlap validation `and` vs `or`, hour-only/minute-only digit validation, parse field swap, format boundary 1439/0, float/string returns, TypeError substitution, measure `slots.py` coverage |
| H19 `topological_order` | 20 | Shallow 0.500; visible 0.250 | Self-edge check removal (currently no mutant), string/dict edge item, swap before/after, unknown endpoint `or`→`and`, indegree init=1, FIFO/input-order tiebreak, duplicate-node behavior, return nodes alias, inner edge-list mutation, larger/multi-char/Unicode label graphs |
| H20 `parse_cents` | 20 | Error-only 0.550 pass; visible 0.350 | Group extraction/wrong dollars, bool/non-int return, newline/tab/CR explicit, Unicode `$`/fullwidth digits, valid `$0` rejection, fractional default/arity, str-subclass, `match is None` exception path; reduce over-clustered regex-line mutants |
| H21 `LogBook` | 19 | Shallow 0.789; partial API 0.579 pass | recent TypeError invalid limit, `limit is None` branch, count wrong/TypeError/float/bool, append level validation atomicity, remove allowed level, clear-on-empty/None return, recent limit>len, constructor args, record tuple types |
| H22 `tokenpkg` | 20 | Visible 0.700 pass; tokenize-only 0.650 pass | Sorted output, uppercase excluded/underscore preserved/hyphen behavior, empty token `[""]`/None, token_counts swallows ValueError/zero keys/count-1 keys/float-bool counts, case-sensitive reimplementation, str-subclass, measure `freq.py`, independent metamorphic properties |
| H23 `parse_date` | 21 | Error-only 0.524 pass; visible 0.429 | Month-specific table corruption (April 31/Jan 30), Unicode digit acceptance, single hyphen-position, year-slice wrong, reject 9999, bool/float return parts, TypeError format, 30-day upper bound, independent `datetime.date` oracle |
| H24 `fnv1a32` | 16 | Visible 0.750 pass; shallow 0.875 | Str-subclass (`type is str`), bool/float/string return, 16-bit mask, ASCII/UTF-16 encoding, skip first byte, reset/constant handling, surrogate policy, independent concrete Unicode expected vectors; remove tautological gold assertion |

## Prioritized Expansion Plan

### P0 — Evaluation integrity and additive scorecard (do first; no fixture refreeze required for metrics)

1. **Mutation outcome classifier** (`harness/invariant/support/mutant_outcomes.py`):
   - Classify mutant run as `assertion_fail`, `behavioral_error`, `timeout`, `import_error`, `collection_error`, `infra_error`, `pass`.
   - Never count `timeout`/`infra` as valid/caught; report legacy `mutation_score` plus `mutation_score_clean`.
   - Track `defined/applied/invalid/valid/caught` counts and fixture errors.
2. **Fixture self-audit**:
   - Fail/report if any defined mutant fails to apply, leaves source syntactically invalid, or is not caught by gold tests (unless explicitly annotated equivalent).
   - Fix H10 M01, H11 M06/M10 literal `\n` immediately (intentional fixture update + freeze manifest update), then rerun fixture audit.
3. **Rich additive metrics in `validate_one`/bench**:
   - `mutations_attempted`, `applied`, `valid_mutant_ratio`, `survivors`, `kill_count_by_test`, `unique_killers`, `behavioral_test_ratio`, `max_kills_by_single_test`, `distinct_kill_vectors`.
   - Per-test kill matrix preserved (bounded) from existing `runs`.
   - Surface existing static stats (case_coverage, exercised_coverage stats, negative/partition/assertion profile, obligation counts/measured flag).
4. **Meaningful coverage**:
   - Body-line coverage excluding import/def headers; nonzero coverage gate in quality tiers.
   - Add branch/arc coverage metric.
   - Union target files across all contract exports/invariant targets, including secondary modules (H14 accounts, H18 slots, H22 freq).
   - Keep legacy coverage keys unchanged; additive quality fields.
5. **Quality scorecard** (`harness/invariant/support/quality_scorecard.py`):
   - Versioned additive `report["quality_scorecard"]` with Q0 legacy, Q1 credible, Q2 strong, Q3 exhaustive tiers.
   - Q1: `baseline_ok`, clean mutation outcome/no timeout, valid mutant ratio threshold, body coverage, weak/vacuous assertion ratio, combined-suite pass.
   - Q2: clean mutation score/strict or configured high score, branch coverage threshold, unique killers/diversity, source mutation score/classes, negative/raises/boundary/partition/order-isolation metrics.
   - Q3: property/metamorphic relation evidence, equivalent-refactor stability, clean semantic audit (zero unverified/contradictions) or explicit review.
   - Keep existing `pass`/`strict_pass`/summary keys unchanged by default; add aggregate clean/quality tier metrics.

### P1 — Expand mutation matrices (generic operator classes, then fixture additions)

Add operator classes generically across all tasks/fixtures:

- **Validation/error** per branch: remove/flip type guard, bool-as-int per independent parameter, wrong exception class, error-context, empty/whitespace/str-subclass/sign/unicode-digit acceptance, boundary valid/invalid both sides.
- **Boundary/partition**: `<`↔`<=`, off-by-one valid/invalid, empty/singleton/multi, exact length/bound, gap-by-1, remainder-zero, leading-zero/no-max-length.
- **Transformation/algorithm**: formula term swap, floor/ceil/round, arithmetic ±1, index/loop skip-first/skip-last/reverse/termination, parity/order/accumulation.
- **State/sequence/ordering**: duplicate-before-full, rejected-op leaves state unchanged, shared/multi-instance state, capacity=1 sequences, order/lexicographic tie-break, window reset/boundary, count/quota/eviction.
- **Aliasing/immutability**: return input/internal alias, reuse rows/pairs/lists, mutate input/nested pairs, sort/reverse in place.
- **Return/oracle**: exact `int`/not-bool, list vs tuple vs dict vs str, `None` return, truthy/falsy values, constants value/type/order/membership, edge empty behavior.
- **Default/signature**: changed default value, omitted default, keyword-only `*` removal, argument forwarding/swapping/call count.

Also reduce redundancy/collisions: assign `mutation_class`/`operator` tags, report class kill ratio and distinct behavior-class coverage, cap/curate over-clustered mutants on a single regex line. Set per-domain/per-export minimum mutant counts and prevent one invalid/unapplicable mutant from silently disappearing.

### P2 — Stronger generated-test quality gates and behavioral checks

1. **Polarity and obligation coverage**:
   - Require at least one valid-output assertion and one negative/raises check for each validation-rich contract.
   - Gate on `has_negative`/negative test metadata where meaningful; require exact exception class checks, not generic `Exception`.
   - Require per-clause/per-export/per-module evidence and per-invariant contribution (`invariants_with_kills`, `invariants_with_executed_assertions`), not `n_tests > 0`.
2. **Oracle strength / anti-tautology**:
   - Make weak-assertion/literal-only/relational-missing/self-referential/constant comparisons blocking in quality tiers.
   - Detect `assert got == target(...)` tautology? (specifically duplicate-call same function on both sides/self-comparison); require independent literal vectors or independent reference/model for computation invariants.
   - Require exact return type checks where contract declares them.
3. **Suite isolation/determinism**:
   - Run baseline combined suite, reversed order, and repeat; record order-dependent/flaky tests; fix first-fail flake blind spot.
4. **Executed assertions/vacuity**:
   - Intersect AST assert lines with coverage trace; flag zero-executed assertions/weak assertion ratio; ignore skipped/xfail-only tests for quality.
5. **Runtime source mutants**:
   - Use/extend generic `invariant_source_mutants.py` at grading time on `impl_ws` with class tags (`return`, `error`, `state`, `order`, `alias`, `type/validation`, `boundary`, etc.); run capped batched CPU evaluation in Q2+ tiers; never let infra/timeout count as kills.
6. **Property/metamorphic metrics**:
   - Reuse generic relation vocabulary from contract/invariant text (`idempotence`, round-trip, symmetry/order/copy/boundary/state); score relational assertion ratio and source-mutant class kills; fail closed for ambiguous prose; don't infer hidden values.
7. **False-positive/stability check (Q3)**:
   - Apply generic semantics-preserving refactors (rename locals/helpers, reorder independent statements) to impl workspace and verify generated tests still pass.

### P2 — Fix specs/ambiguities before requiring stricter checks

Resolve explicitly in public specs/contracts (otherwise stricter grading risks unfair baseline failures):

- H1: `.capacity` public attribute? item types/mutability, error messages.
- H2: keyword-only enforcement, exact int return/not-bool, error messages.
- H3: ASCII vs Unicode alphanumeric, lower vs casefold, empty/punctuation output, max_len exhaustive rules.
- H4: SourceError message/attributes (or remove gold message dependence), invalid retries/sleep/client behavior, response identity, constants types/values, sleep call timing.
- H5: clock call frequency/caching/side effects, non-numeric/negative/NaN clock, unhashable keys, error messages, bool identity.
- H6: list span records accepted? negative endpoints/point intervals allowed, new-list identity, exact errors, tie sorting, set/generator rejection.
- H7: bytes/str subclass, exact bool identity, Unicode lookalikes.
- H8: code points vs graphemes, case/whitespace preservation, Unicode equality, output type guarantees.
- H9: shallow vs deep element copy, output-row independence explicitly, error precedence.
- H10: leading zeros explicitly allowed; no max length; Unicode digit explicit rejection; exception messages not graded.
- H11: shallow copy semantics, error precedence items vs groups, arbitrary groups upper bound.
- H12: transposition costs 2 explicitly; code-point vs grapheme; exact int return.
- H13: collation/case sorting, whitespace-only plates, instance state independence, error messages.
- H14: ASCII validation pre/post uppercase (`ß`, `ı`, ligatures), whitespace set stripped, negative amounts allowed, error precedence, shallow copy.
- H15: no maximum component length (prevent invented bounds); trailing extra empty invalid; sign/underscore/whitespace explicit.
- H16: no upper bound on n/output; error precedence; exception messages.
- H17–H24: package `__init__.py` requirement consistency, str-subclass semantics, H19 code-point lexicographic ordering and inner-edge immutability, H20 single `$` wording, H21 empty message/huge limit/constructor args/exact int count, H22 token_counts validation/dict order, H23 proleptic Gregorian/leap/bool-int boundaries, H24 unpaired surrogate/UnicodeEncodeError policy and public constants status.

### Freeze/version management

Because `design_heldout_freeze.py` hashes spec, visible tests, files, contracts, invariants, gold tests, and gold mutations:

- First land additive metrics/scorecard without changing frozen fixtures; verify legacy sweeps remain comparable.
- Then apply fixture mutation/gold-test/spec fixes as a deliberate freeze revision with new manifest/version, documenting changed hashes and fixture self-audit results.
- Do not add task-shaped heuristics to core `harness/`; mutations/expectations/spec data stay under fixture data, while generic mutation operators/quality metrics live in harness support modules per new AGENTS anti-tailoring rule.

## Concrete Implementation Order

1. **Evaluation integrity + additive scorecard (P0)**: outcome classifier, fixture self-audit, clean mutation and coverage metrics, target union, kill matrix/diversity metrics, static stats surfacing, Q1/Q2/Q3 scorecard report-only. Add CPU tests (`test_invariant_quality_scorecard.py`, extend `test_invariant_source_mutants.py`, `test_design_heldout_bench.py`, coverage tests).
2. **Fixture defect fixes + freeze vNext (P0/P1)**: fix H10/H11 literal `\n`, H1 `.capacity`, H4 private/message assertions, target module coverage, then update freeze manifest intentionally. Run fixture self-audit; all defined mutants applied/valid and caught by gold tests.
3. **Expand mutations/gold tests (P1)**: add generic operator classes and per-case additions table; retag/balance classes; update gold tests to kill every new mutant; ensure no tautological/unspecified assertions.
4. **Runtime source mutants + suite isolation + polarity/tautology/executed-assertion gates (P1/P2)**: implement generic modules and scorecard gates, keep legacy Q0 pass/strict unchanged; run CPU gates.
5. **Spec clarifications (P2)**: update public specs/contracts/answers where required, add tests; freeze revision.
6. **A/B validation**: CPU selftest/red checks first; then run full suite via `gpuq` with quality reporting/tier vs existing baselines (`full-suite-speedup2-20261231`, `full-suite-posttailoring2-20270101`); compare legacy pass/strict plus Q1/Q2 tier distributions and wall/token/CPU overhead. Do not use paid APIs; GPU jobs must go through `gpuq`.

## Bottom Line

Yes, the evaluation suite can be expanded substantially. Highest leverage is not adding more LLM critics but making deterministic grading stricter and richer:

- fix broken mutants and denominator leakage;
- replace/augment single aggregate mutation score with per-domain/per-export/class/clean metrics and Q-tier scorecards;
- measure and gate body/branch coverage across all required modules;
- expand mutation matrices with generic operator classes;
- enforce positive+negative polarity, boundaries/partitions, oracle independence/anti-tautology, suite isolation, and property/metamorphic evidence;
- fix brittle gold tests and clarify public specs before enforcing stricter checks.

This is complementary to the post-tailoring harness remediation: keep held-out fixture data frozen until an intentional freeze revision, and keep all generic evaluation mechanics in harness modules under the anti-tailoring rule.
