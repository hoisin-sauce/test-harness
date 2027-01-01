# Adaptive plan probe - grading notes

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart),
> `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use
> `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a
> subsystem/research/evidence note, not the canonical onboarding or operating rules.

Probe: `buildchain/adaptive_plan_probe.py`, levels in `adaptive_plan_probe/levels.py`.
Real harness planner prompt (`PLAN_PHASES_SYS`), expected phase structure hidden (grader-only rubric).
Variants: `xxs_131k`, `xxs_96k`, `xs_96k`, `xs_65k` (Qwen4 35B-A3B IQ2 at different ctx).
Per variant: greedy + 8 sampled candidates (temp 0.8, top-p 0.95, top-k 20, MTP draft 6).

## Level 1 (20 files, 15 spec bullets) - job-565de9c7, 480 s

All variants broadly equivalent:

- Greedy plans all valid; one `xxs_96k` sample hit the length cap and lost invariants.
- XS greedy invariants slightly richer (concept coverage 0.60 vs 0.40 for XXS).
- Fixed hidden four-group strict order was too rigid for valid alternative groupings (0 for all).

| variant | n | succ | inv mean (min) | concepts | dep_ok | dup files |
|---|---|---|---|---|---|---|
| xxs_131k | 9 | 9 | 5.6 (3) | 0.556 | 9/9 | 3 |
| xxs_96k | 9 | 8 | 4.3 (0) | 0.478 | 9/9 | 0 |
| xs_96k | 9 | 9 | 6.7 (5) | 0.667 | 8/9 | 0 |
| xs_65k | 9 | 9 | 5.9 (4) | 0.611 | 9/9 | 1 |

## Level 2 (28 files, 21 spec bullets) - job-7d154fcf, 399.8 s

Every candidate passed base shape/coverage (9/9 per variant, base score 15/15, 4 phases,
goals <= 10 words, zero errors). Differences are in invariant richness, dependency
completeness and file-assignment cleanliness:

- Greedy XXS: `[registry,policy,telemetry,config] -> [base+13 adapters+router+cache+metrics+normalize+pipeline] -> [journal+store v5+run] -> [cli+doctor]`, 5 invariants, dep_complete 0.
- Greedy XS: `[registry,policy,telemetry] -> [config+cache+base+13 adapters] -> [router+metrics+normalize+pipeline] -> [journal+store v5+run+cli+doctor]`, 9 invariants, dep_complete 1.
- `xs_96k` and `xs_65k` outputs are identical (same greedy/batch plans) at this prompt size.
- One `xxs_96k` sample degenerated to a single invariant; XXS samples occasionally assign
  cli/doctor/base to two phases; XS samples never do.
- Max phase size: XXS greedy packs 19 files in one phase; XS greedy 16.

| variant | n | succ | inv mean (min) | concepts | dep_ok | dup files |
|---|---|---|---|---|---|---|
| xxs_131k | 9 | 9 | 5.1 (4) | 0.569 | 8/9 | 9 |
| xxs_96k | 9 | 9 | 4.3 (1) | 0.486 | 6/9 | 2 |
| xs_96k | 9 | 9 | 5.7 (2) | 0.618 | 8/9 | 0 |
| xs_65k | 9 | 9 | 5.7 (2) | 0.618 | 8/9 | 0 |

Interim conclusion L1-L2: no separation on validity (everyone plans successfully);
mild quality edge to XS on invariants/dependency completeness/file cleanliness;
`xxs_96k` consistently weakest. Escalated to level 3 (34 files, FILES list hidden).

## Level 3 (34 files, 28 spec bullets, FILES hidden) - job-f87c67ea, 8m44s

All variants still covered all 34 files with the FILES list hidden. XS was best here;
`xs_65k` had the first length-cap failure (one candidate ran to 3600 tokens, unparseable).

- Greedy XXS again assigned cli/doctor to two phases; XS greedy was cleanly layered.
- XXS duplicated file assignments in 9 candidates each; XS 1 / 0.
- `xs_96k` and `xs_65k` diverge at L3 (no longer identical), likely batching nondeterminism.

| variant | n | succ | inv mean (min) | concepts | dep_ok | dup files |
|---|---|---|---|---|---|---|
| xxs_131k | 9 | 9 | 5.1 (4) | 0.530 | 9/9 | 9 |
| xxs_96k | 9 | 9 | 5.1 (4) | 0.530 | 9/9 | 9 |
| xs_96k | 9 | 9 | 6.1 (5) | 0.561 | 9/9 | 1 |
| xs_65k | 9 | 8 | 5.6 (0) | 0.530 | 8/9 | 0 |

## Level 4 (44 files, 39 spec bullets, FILES hidden, phase budget) - job-4f1ce406, 14m25s

First level where success dropped below 9/9 for every variant (7/9 each). The explicit
constraints worked as intended: duplicate file assignments went to 0 for all variants
(vs 9 for XXS at L2/L3) - XXS complies when exactly-once is stated.

Failure breakdown (greedy + 8 samples):
- `xxs_131k`: missed search_sessions.py in one plan; one length-cap truncation.
- `xxs_96k`: one length-cap truncation; one plan missed scheduler.py; one plan broke the
  12-file phase budget (13 files in a phase).
- `xs_96k`: both failures were length-cap truncations (plans ran past 3600 tokens).
- `xs_65k`: one length-cap truncation; one plan invented `whack26/research/config.py`
  and `whack26/research/store.py` (wrong directory) and missed the real config/store.

| variant | n | succ | inv mean (min) | concepts | dep_ok | dup files |
|---|---|---|---|---|---|---|
| xxs_131k | 9 | 7 | 4.2 (0) | 0.319 | 8/9 | 0 |
| xxs_96k | 9 | 7 | 4.7 (0) | 0.426 | 8/9 | 0 |
| xs_96k | 9 | 7 | 4.3 (0) | 0.396 | 7/9 | 0 |
| xs_65k | 9 | 7 | 5.3 (0) | 0.400 | 8/9 | 0 |

## L4 long-cap rerun (n_predict=4800) - job-a172bd45

Question: with more output budget, does XS pull ahead of XXS at L4?

- `xxs_131k`: 7/9 success, still one length cap, 8/9 harness valid.
- `xs_96k`: 7/9 success, **zero** length caps, 9/9 harness valid.

So the cap was not the only differentiator: both families stay at 7/9 on L4 even
when truncation is removed. No scope between L3 (34) and L4 (44) showed "XS can,
XXS cannot" - the two families are equivalent on these theoretical tasks, and
L4 is a shared ceiling.

## Budget extension and max-capability loop (L6)

Policy adopted: a length-cap stop is a budget artifact, not a planning failure.
The probe now retries a capped candidate with a larger cap (`--extend-on-length`,
`--max-n-predict`, `--extend-step`) and records every extension per candidate.

Level 6 added (54 files, 49 spec bullets, FILES hidden, 4-5 phases, <=14 files
per phase) with scrape store/preload/process/classify/compare,
validation adapter/collection, pitfalls extract/pipeline and judge evidence.
`job-cd631794` runs `xs_96k` at L6 with 4800 base cap extending to 8192, to find
the maximum capability of XS; if it still succeeds, a level 7 will escalate further.

## XS max-capability ladder (xs_96k only)

The repo file pool was incremented at every level (same task family, FILES hidden,
phase-budget constraint with a per-level file cap) until quality degraded:

| Level | Files | Cap | Base+samples | succ | strong | length caps | notes |
|---|---|---|---|---|---|---|---|
| L6 | 54 | 14 | 9 | 9/9 | 8/9 | 0 | 6/9 needed extension |
| L7 | 66 | 16 | 7 | 7/7 | 5/7 | 0 | 2 samples chose 4 phases (17-18 files) |
| L8 | 78 | 18 | 6 | 5/6 | 4/6 | 0 | 1 sample missed 2 files; 1 chose 4 phases/22 files |
| L9 | 90 | 20 | 6 | 5/6 | 2/6 | 0 | 3 samples chose 4 phases (22-24 files); 1 missed a file |

Interpretation: XS keeps producing *valid* plans up to 90 files (5/6), but full
constraint compliance collapses at L9 (2/6 strong): the planner fails to switch
to 5 phases and balance 90 files under the 20-file cap. All L9 candidates needed
at least one budget extension (10-28k output tokens total), so output budget -
not context - is the next bottleneck. Practical fully-compliant ceiling roughly
66-78 files; validity ceiling ~90+ files.

### XXS cross-check at L9 (xxs_131k, same settings) - job-6696a62f

| variant | succ | strong | phases chosen | failure modes |
|---|---|---|---|---|
| xs_96k | 5/6 | 2/6 | 5,5,4,4,4 (+greedy 5) | 3x phase cap (4 phases, 22-24 files), 1x missing file |
| xxs_131k | 4/6 | 4/6 | 5,5,5,5,5 (+greedy 5) | 1x missing file, 1x 4 phases with 14 files missing |

XXS can do L9 about as well as XS - it even kept 5 phases in 5/6 samples and had a
higher strong rate this run. With n=6 these differences (5/6 vs 4/6 success,
2/6 vs 4/6 strong) are not statistically meaningful. The capability boundary is a
property of the model family, not of the quantization variant.

## Final comparison

Across L1-L4 the four variants are broadly equivalent for theoretical planning up to
44 files: every level had all variants planning successfully, with differences within
noise. The consistent (small) tendencies:

- XS invariants are slightly richer and XS greedy dependency chains slightly more
  complete (L1-L3).
- XXS duplicates files across phases more often when the task does not spell out
  exactly-once assignment, and had slightly more content errors (missing files,
  phase-budget violations) at L4.
- `xxs_96k` was the weakest individual variant (degenerate 1-invariant plan at L2,
  most dep_ok misses at L2).
- `xs_96k` and `xs_65k` are the same weights: outputs were identical at L1 prompt size,
  identical at L2, and only slightly divergent at L3/L4.
- Throughput: XXS decodes faster on average (e.g. L2 31-33 tok/s vs 24-31 tok/s for XS).
- No variant showed a qualitative planning failure; at L4 the shared bottleneck is the
  3600-token output cap on long plans, not reasoning differences.

Practical implication: XXS remains a reasonable operational default for planning;
all-XS is not measurably better on these theoretical tasks. A larger n_predict would be
needed to separate truncation from quality at L4 scale.

## AST mutation operator search (ast_mutant_search.py, CPU)

Nine AST operators applied to the three gold fixture modules and graded with the
gold tests: 27 mutants, 18 applicable, 12 caught, 6 survived, 9 not applicable.

- Highest-value operators (caught in every fixture where applicable):
  negate first if, first return -> None, replace first comparison with True,
  drop last statement, flip boolean constant.
- Survivors were all invariant-equivalent mutations, not test gaps: docstring
  truncation, mutation of the unreachable final raise, and order-insensitive
  abstract merges. This is the known over-approximation of AST mutants - they
  guarantee applicability, not that the mutation violates the invariant.
- Recommended default AST operator set: negate_if, return_none, compare_to_true,
  drop_stmt, bool_flip (truncate_str only outside docstrings).
