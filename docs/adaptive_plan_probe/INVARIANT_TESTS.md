# Invariant -> Tests system

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart),
> `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use
> `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a
> subsystem/research/evidence note, not the canonical onboarding or operating rules.

Derive executable tests from model-authored invariants, validate them, and grade
them against ground-truth mutants. Everything here is CPU-testable; model runs go
through `gpuq`.

## Components

- `tools/invariant_tests.py` - the pipeline.
  - `normalize_invariants`: accepts `list[str]` or structured
    `{id, statement, target, covers, oracle}`.
  - `build_generation_prompt`: source of the target module (default) plus an API
    card of exact public signatures (default); no thinking mode.
  - `parse_generation`: normalizes `{tests:[{name,kind,code}], mutations:[...]}`.
  - `ast_problems`: rejects tautologies, network imports, missing assertions
    (`pytest.raises/warns` count), non-test modules.
  - `generate_tests`: one call per invariant, all in flight at once (fanout);
    extends the cap on `finish_reason == length`; retries unparseable replies.
  - `generate_validated`: repair round driven by the pytest failure tail; keeps
    the best attempt (baseline passes > more valid tests).
  - `validate_one`: guards, baseline, stability rerun (flaky tests excluded),
    mutation matrix with import-preserving mutant filtering, mutation score,
    optional target coverage via stdlib trace.
  - Verdicts: `enforced` / `weak` / `invalid` / `no_test`.

## Ground truth: gold white-box fixtures

`tools/test_invariant_tests.py` (invalidate) and `tools/test_invariant_gold.py`
(retry/backoff, dedupe/ranking). Each gold is a small correct module, the
invariant statement, MULTIPLE white-box test files (positive, negative, boundary,
idempotence, reference-based property matrix) and a mutant set of distinct
misreadings. A gold counts only when graded `enforced` with mutation score 1.0,
>= 3 valid mutants and target coverage reached. No gold-specific exceptions
exist in the pipeline.

## Mutant strategies (ledger)

| strategy | source | applicable | caught by gold tests | notes |
|---|---|---|---|---|
| self | model, no source | 0/6 | - | anchors do not exist in the tree |
| grounded | model, source in prompt | 6/6 | 5-6/6 | finds gaps real tests miss |
| ast | automatic AST mutation | always | 5/5 | most reliable, invariant-equivalent survivors possible |
| ast_targeted | AST mutation scoped to the target function | always | 4/4 | disjoint from ast, same catch rate |

AST operator search (`ast_mutant_search.py`, 13 operators x 3 fixtures):
viable operators are `negate_if`, `return_none`, `compare_to_true`,
`drop_stmt`, `bool_flip`, `number_bump` and `dict_key_change` when the constant
is observable. Survivors are invariant-equivalent mutations (docstrings,
unreachable code, order-insensitive merges, relative-rank-preserving bumps) -
the known over-approximation of AST mutants.

## Measured results (real model, xxs_131k unless noted)

- Gold-fixture validation with source grounding: store enforced 0.70,
  rank enforced 0.75, retry weak 0.444; plain streams invalid (2-3 of 6 streams
  ever produce a baseline-passing test).
- Grounding is mandatory for rank (6/6 grounded enforced vs 0/6 plain); store
  is robust both ways (12/12 enforced, all 0.70).
- Thinking mode must be off for generation; otherwise the reply burns the whole
  budget in reasoning and never emits JSON.
- The API card lifted plain streams from 0/6 to 2/6 graded (store:plain enforced
  0.60, rank:plain weak 0.375).
- Repair alone does not fix semantic misreadings (a test that assumed the prefix
  matched the key rather than the stored source stayed broken) - grounding does.

## Clause split: the kept fix for multi-clause invariants

Retry invariant (4 clauses) split into one generation prompt per clause, tests
merged and graded against the same hand-written mutants:

| configuration | grounded | plain | overall |
|---|---|---|---|
| unsplit (baseline) | 0/6 | 0/6 | 0/12 enforced, mean 0.291 |
| clause split (4 repeats) | 3/4 | 2/4 | 5/8 enforced, mean 0.653 |
| clause split (n=6) | 5/6 | 3/6 | 8/12 enforced, mean 0.602 |
| pooled | 8/10 (80%) | 5/10 (50%) | **13/20 (65%)** |

- The first strict (mutation score 1.0) enforced retry test came from clause split.
- Unsplit baseline is 0/12; clause split is the only kept change that moves the
  retry reliability boundary.
- Implemented in tools/invariant_clause_split.py and wired into the bench via
  CAP_BENCH_CLAUSE_SPLIT=1 (explicit clause overrides for retry/store/rank).

## Reliability map (final measurements)

| invariant | configuration | enforced | strict (score 1.0) | mean score |
|---|---|---|---|---|
| store | unsplit (kept) | **12/12** (plain 6/6, grounded 6/6) | 0/12 | 0.70 |
| store | clause split | 4/8 (grounded 4/4, plain 0/4) | 0/8 | 0.775 grounded / 0.35 plain |
| rank | unsplit (kept) | 6/12 (grounded 6/6, plain 0/6) | 0/12 | 0.729 grounded / 0.125 plain |
| rank | clause split | 4/8 (grounded 4/4, plain 0/4) | 0/8 | 0.625 grounded / 0.156 plain |
| retry | unsplit | 0/12 | 0/12 | 0.291 |
| retry | clause split (kept for retry) | **13/20** (grounded 8/10, plain 5/10) | 1/20 | 0.602-0.653 |

Routing: **unsplit** for store-like (12/12) and rank-like (grounded 6/6 @0.729;
clause split lowers grounded score to 0.625 and does not fix plain); **clause
split** only for multi-clause invariants where unsplit fails (retry 0/12 ->
13/20). Clause splitting is not a universal improvement - it regressed store
plain 6/6 -> 0/4 and reduced rank grounded score 0.729 -> 0.625.

## Reliability decision

Training-fixture expansion stays **gated**:
- enforced (mutation score >= 0.5): routed configuration totals 31/44 (70%):
  store 12/12, rank grounded 6/6 (plain 0/6), retry 13/20.
- strict (mutation score 1.0, every semantic class encoded): **1/44** (only one
  retry clause-split stream). Generated tests pass baseline and catch 50-87% of
  hand-written mutants, not 100% - a strict-sensitivity mechanism is still
  needed before training fixtures are expanded.

## Rejected methodology changes (simulated)

- plan-first (equivalence classes first): mean 0.222, no enforced.
- best-of-N (observable selection): selected 0.333 vs oracle 0.361, enforced 1/4.
- critic rounds=2: 0/4 enforced, worse.
- multi-failure repair: mean 0.222, worse.
- single-scenario prompt: 0/4 enforced.
- two-stage thinking->grammar repair: 0/4 enforced, 1/4 baseline-passing.
- multi-stream sampling with varied top-k/temperature: no valid mutants gained.
- exemplar prompt alone: 1/8 enforced, mean 0.347 (marginal).
- clause split + exemplar combined: 4/8 enforced (mean 0.486) vs clause split
  alone 5/8 (0.653) - rejected.
- hot sampling for mutants: 5/5 unparseable.

## Current CPU status

- 14 gold fixtures (G1-G14) all enforced at mutation score 1.0; all verified
  exhaustive by the adversarial AST check (survivors only invariant-equivalent).
- 110 invariant-related tests passing.

## Adversarial generation (red-team implementation)

tools/invariant_adversarial.py asks the model to rewrite the target module so
it passes the generated tests but breaks the invariant on an unexercised edge
case; evaluated on CPU against the generated suite and the authoritative gold
tests (survivor = passes generated AND fails >=1 gold test). Wired into the
bench via CAP_BENCH_ADVERSARIAL (candidates per suite), storing generated test
code and adversarial sources/verdicts in the result JSON.

Result (job-7c45a0f4, retry clause split x4 repeats, 2 candidates/stream):
all 16 adversarial replies parsed; all 16 passed the generated tests; raw
gold-test verdicts were 15 pass + 1 fail (BACKOFF + range change). A semantic
probe (non-RETRYABLE 5xx statuses 501/505/507/599 must raise SourceError
immediately) found **10/16 candidates genuinely incorrect** (all use
`400 <= status < 500` instead of `>= 400`). Generated tests caught none of
the 10 (escape rate 10/16 = 62.5%); 9 of the 10 also escaped the original G2
gold tests. Adversarial generation therefore found a real semantic gap in both
generated and gold suites. G2 gold tests were expanded by a subagent (new
explicit 501/505/507/599 test + matrix sequences + mutant) and now catch all
10 true adversaries; reference passes. 6/16 replies were byte-identical to the
reference (claimed violation not implemented). One r3 candidate hung tests to
the 180s timeout (15min) - add a per-test timeout cap for adversarial eval.

## All-fixture pipeline benchmark (M42)

buildchain/invariant_allfixtures_bench.py runs the generation pipeline over all
14 gold fixtures in one combined workspace and grades each suite against its
gold mutants (enforced / strict / survivor classes). Use
analyze_allfixtures.py to grade results. Baseline job-02b8ff1c queued
(grounded stream, 1 repeat, critic on). This is the iteration harness for the
current goal (adequate tests across the 14 fixtures before training-fixture
expansion).

## Staged pipeline candidates for all-fixture iteration (M41, M43, M46)

- M41 `tools/invariant_adversarial_repair.py`: repair generated suites by
  adding tests that pass reference and fail a differing adversarial candidate.
  Result: 0 accepted tests across 8 retry streams -> rejected as ineffective.
- M43 `tools/invariant_checklist_critic.py`: source-grounded mutation-aware
  assertion-checklist critic + source-grounded repair; enabled via
  CAP_ALLFIX_CRITIC_VARIANT=checklist.
- M46 `tools/invariant_obligations.py`: deterministic AST source obligations
  (raises/branches/defaults) as a numbered prompt card; enabled via
  CAP_ALLFIX_OBLIGATIONS=1.
- M45b recommended post-baseline strategy: grounded dual-candidate monotonic
  union (unsplit + split candidates, stable baseline-passing tests only) with
  paired repeated A/B; keep hidden gold only in grading.
- All-fixtures bench --selftest verified all 14 gold fixtures enforce 1.0
  against their own gold mutants (SELFTEST fixtures=14
  all_enforced_strict=True).

## Gap-repair 3-repeat arm final (job-1fc2b264, M67)

**42/42 enforced** (14/14 fixtures in ALL 3 grounded repeats), **26/42 strict**,
mean **0.959**, no weak/invalid. Per-fixture mean / strict-runs-of-3:
G1 .833 0/3; G2 .967 2/3; G3 .875 0/3; G4 .974 2/3; G5 .953 1/3;
G6 .922 1/3; G7 .976 2/3; G8 1.000 3/3; G9 .980 2/3; G10 1.000 3/3;
G11 1.000 3/3; G12 1.000 3/3; G13 1.000 3/3; G14 .947 1/3.
Two consecutive 3-repeat combined arms achieved 14/14 enforced in every
repeat; strict coverage improved 21/42 -> 26/42 and mean .928 -> .959.
Remaining strict gaps: G1/G3 0/3; G5/G6/G14 1/3; G2/G4/G7/G9 2/3.

## Final 3-repeat combined arm (job-72d64dcc, M65)

**42/42 enforced** (14/14 fixtures enforced in ALL 3 grounded repeats),
**21/42 strict**, mean mutation score **0.928**; no weak/invalid streams.
Per-fixture mean / strict-runs-of-3:
G1 .700 0/3; G2 .833 0/3; G3 .958 2/3; G4 1.000 3/3; G5 .881 0/3;
G6 .980 2/3; G7 .976 2/3; G8 1.000 3/3; G9 .863 0/3; G10 1.000 3/3;
G11 1.000 3/3; G12 .947 2/3; G13 .952 1/3; G14 .895 0/3.
Adequacy (enforced >=0.5 across all 14 fixtures) is now demonstrated
consistently across 3 repeats. Strict edge coverage still has gaps (G1/G2/
G5/G9/G14 0/3 strict; G13 1/3); next queued arm job-1fc2b264 tests M61/M62/
M64 prompt + deterministic gap repair over 3 repeats.

## Combined 3-repeat arm preliminary (repeats 0-1, job-72d64dcc raw)

CPU grade-only of persisted repeats 0-1:
**28/28 enforced, 16/28 strict, mean 0.937**. Every fixture enforced in both
repeats; per-fixture mean/strict-runs:
G1 .700 0/2; G2 .850 0/2; G3 1.0 2/2; G4 1.0 2/2; G5 .857 0/2; G6 1.0 2/2;
G7 .965 1/2; G8 1.0 2/2; G9 .853 0/2; G10 1.0 2/2; G11 1.0 2/2; G12 1.0 2/2;
G13 .976 1/2; G14 .921 0/2. Repeat 2 pending; targets now G1 .7, G2 .85,
G5 .857, G9 .85, G14 .92 for strict coverage.

## Fresh model-run A/B results (M58)

- Obligations arm (raw generation job-c3baf6b8, current-code CPU grade-only):
  **13/14 enforced, 3 strict (G10,G11,G12), mean 0.844**; only G14 weak .421.
- Partial-repair arm (job-e2922a74, current-code CPU grade-only): **14/14
  enforced, 3 strict (G4,G9,G10), mean 0.806**; borderline G3 .500, G11 .588,
  G14 .526. This is the first fresh model run with all 14 fixtures enforced.
- Baseline original: 8/14 enforced, 1 strict, mean .644.
- Remaining: repeat consistency (1 repeat so far), strict coverage, G14 in
  obligations arm, borderline G3/G11/G14 in partial arm. Combined
  obligations+repair_partial arm job-1e64551a queued (loads sequence/composition
  obligations M59 and all latest fixes).

## All-fixture baseline measured (M42, job-02b8ff1c)

Grounding + API card + repair + critic, 14 fixtures, 1 grounded repeat:
- **8/14 enforced, 1/14 strict (G6=1.0), mean 0.644**; weak G3 .375, G4 .462,
  G8 .467, G9 .235; invalid G11, G14.
- Root causes: tautology guard rejected legitimate `try/except` fallback
  `assert False` tests; partial baseline failures never triggered repair;
  some generated tests invented wrong module/field names.
- Guard fix M47 (allow constant-false assert inside try with specific
  non-broad handlers) CPU replay of the same generated suites:
  **13/14 enforced, 2 strict (G6=1.0, G10=1.0), mean 0.767**; G4 .846, G8 .733,
  G9 .882, G11 .412(weak), G14 .526; only G3 remains weak .375.
- M47b exact-identifier rule added to GENERATOR_SYS; M48 repair_partial staged
  (CAP_ALLFIX_REPAIR_PARTIAL=1, job-e2922a74 queued); M46 obligations A/B
  job-bd0a314c queued.

- M50 `normalize_test_imports` (guard replay): re-running baseline suites with
  fixed guard + mechanical import normalization gives **13/14 enforced,
  3 strict (G6, G7, G10), mean 0.813**; only G11 (.412) remains weak.
- G11 diagnosis: only property test passes baseline (alternates push/pop so
  never reaches capacity/overflow); positive overflow test has an extra pop
  logic bug; critic capacity-immutability tests assume a non-existent public
  capacity attribute / fail baseline. G3 diagnosis: most tests failed baseline
  from missing imports/wrong field names; normalization recovers to .625.
- Queued arms: job-bd0a314c (obligations card + guard + exact identifiers +
  API schema + normalization), job-e2922a74 (repair_partial + same fixes).
- Subagent theorising: ranked proposals include baseline-validated per-test
  admission + single-test repair, independent deterministic AST-mutant
  differential repair, reference-model operation-sequence property oracle,
  enriched source witness card + dynamic uncovered-branch repair, and
  monotonic grounded dual-candidate union.

## Open items

- Feed the adversarial counterexample class (non-RETRYABLE 5xx / `400-499`
  range) into repair/critic prompts for retry generation. Staged as
  adversarial-guided repair (M41, tools/invariant_adversarial_repair.py):
  generate new tests that pass reference and fail a differing adversarial
  candidate; job-3ec347ec queued (CAP_BENCH_ADVERSARIAL=2 +
  CAP_BENCH_ADV_REPAIR=1).
- Grade retry-domain prompt simulation job-92680819 (v3; v1 cancelled after
  load stall, v2 lost in scheduler restart).
- Re-run setup after G2 fixture expansion; keep training-fixture expansion
  gated (strict score still low).
- Raise strict (score 1.0) coverage.
- Wire the stage into design (D4) once the reliability map is complete.
- Training-fixture expansion stays gated on demonstrated reliable enforced generation.
