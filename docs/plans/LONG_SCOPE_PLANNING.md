# Long-scope planning tasks: harness design (2026-12-13)

> **Start here:** `docs/ONBOARDING.md`, `AGENTS.md`, and `docs/CODE_QUALITY.md` are the
> canonical onboarding and engineering standard; use `docs/TASK_RUN_CLI.md` for
> current task/kernel/restore runs. This page is a subsystem authoring note:
> task data belongs under `buildchain/longscope/<task>/`; core `harness/` and
> maintained `tools/` code/prompts/comments/defaults/heuristics stay generic (no
> task ids, domain symbols, scenario-specific examples), compatibility
> facades/contracts are preserved, and every failure gets a regression test.
> Keep `tools/run_cpu_checks.py`, `tools/test_harness_purity.py`,
> `harness/quality_ratchet.py`, and `harness/runner/task_lint.py` green; use
> model-free red/reference checks for task edits and `gpuq` for live GPU/model
> runs.

## Why the existing tasks do not test planning

T20 / T240 are *breadth* tasks: N independent files, each patched once, with a
stable prompt prefix. They measure throughput and instruction-following, not
planning:

- every file is independent, so the order of edits does not matter;
- a failure in one file does not constrain the next;
- there is no artifact that must stay consistent across files (no registry, no
  schema, no shared invariant);
- the tests for file *i* say nothing about files *j != i*.

Long-scope planning needs tasks where **the order matters, a global invariant
must hold, and a mid-task mistake is only visible later**. That is what this
harness adds.

## What "long scope" means here (measurable)

| Property | T20/T240 | Long-scope task |
|---|---|---|
| Files coupled by a shared invariant | no | yes (registry/schema/policy) |
| Required edit order | no | yes (declare + execute phases) |
| Plan artifact checked | no | yes (validated JSON plan) |
| Failure propagation | local | cross-file (hidden tests) |
| Mid-task regression detection | end only | after each phase |

## Harness changes (`tools/longscope_task.py`)

1. **Workspace seeding** — copy `whack-26` into `agent/runs/ls<id>-<stamp>/`,
   excluding `.venv`, `__pycache__`, `.pytest_cache`, `cache`. The upstream repo
   is never modified.
2. **Plan stage (mandatory)** — one model call returns JSON:

   ```json
   {"phases": [{"id": 1, "goal": "...", "files": ["a.py"], "symbols": ["X"],
                "tests": ["-k x"], "depends_on": []}],
    "invariants": ["registry keys == adapter names"],
    "risks": ["..."]}
   ```

   The runner validates it before any edit: >= 3 phases, every declared file
   exists, every file that the hidden tests require appears, `depends_on`
   is acyclic and topologically sortable, and invariants are non-empty. A plan
   that fails validation costs a retry and is recorded as `plan_invalid` — this
   is the metric the old harness could not produce.
3. **Phased execution** — per phase the model returns full-file contents for
   the declared files only; the runner applies them, then runs that phase's
   visible tests. A phase that breaks an earlier phase's tests is a
   `phase_regression` and stops the run.
4. **Gates** — visible tests per phase, all visible tests, hidden tests (copied
   in only at the end), and a full-suite shard. Hidden tests encode the
   cross-file invariants.
5. **Reference / red modes** — `--mode reference` applies the task's reference
   files then runs all gates (proves the fixtures are satisfiable);
   `--mode red` runs the gates on the pristine tree (proves the task is not
   already solved). Both are model-free and are the validity protocol.
6. **Metrics JSON** — `plan_valid`, `phases`, `phase_tests`, `files_touched`,
   `hidden_pass`, `visible_pass`, `wall_s`, `tokens_in/out`, `regressions`.

## The three tasks

### LS1 — Source capability registry (cross-file invariant)

Create `whack26/research/registry.py` with a frozen `SourceSpec`, a
`register_source(name, kind, capabilities)` decorator, `SOURCE_REGISTRY`, and
`sources_by_kind()`. Migrate **all 13 research adapters** to register
themselves, and make `pipeline.source_catalog()` derive from the registry.
Hidden invariants:

- registry keys == adapter names built by `_build_adapters`;
- `registry.sources_by_kind("paper") == base.PAPER_SOURCES`;
- `registry.sources_by_kind("dataset") == base.DATASET_SOURCES`;
- capability flags present for the sources that support year filters;
- duplicate registration raises.

Scope: 1 new file + 13 adapter edits + base/pipeline. Order matters (registry
first, then adapters, then the derived sets), which is exactly what the plan
stage must express.

### LS2 — Retry policy with per-source overrides (cross-cutting behaviour)

Add `whack26/research/retry.py` (`RetryPolicy`, `DEFAULT_RETRY`,
`SOURCE_RETRY`, `with_retry`), route `base.request_with_retries` through it,
honour per-source overrides in the adapters, and expose attempt counts via
`metrics.py` / the pipeline result. Hidden invariants:

- 429/503 retried `policy.attempts` times with the declared backoff order;
- 400/404 not retried;
- a per-source override changes the count for that source only;
- attempt counts surface in the result, and successful calls record zero
  retries.

### LS3 — Cache invalidation and schema versioning (stateful, order-sensitive)

Extend `whack26/research/cache.py` with a schema-version namespace, TTL, and
`invalidate(prefix)`, and wire the pipeline so a schema bump misses old entries.
Hidden invariants:

- entries written under schema v1 are not returned after the version bumps;
- TTL expiry is honoured;
- `invalidate(prefix)` removes only matching keys;
- second identical pipeline run hits cache, the run after a schema bump misses.

## Validity protocol (model-free, run every time a task is edited)

> Before editing a task bundle, follow `AGENTS.md` / `docs/CODE_QUALITY.md`: task
> data stays under `buildchain/longscope/<task>/`; keep core `tools/` generic
> and preserve compatibility/contracts. Run `harness\runner\task_lint.py`
> and `tools\run_cpu_checks.py` (purity + ratchet + regression tests) for any
> harness change; use `gpuq` for live model runs and never modify task bundles
> while a full sweep is queued/running.

```
python harness\runner\task_lint.py
python tools/longscope_task.py --task ls1 --mode red        # must FAIL
python tools/longscope_task.py --task ls1 --mode reference  # must PASS
```

`red` proves the task is not already solved; `reference` proves the hidden
tests are satisfiable and the task is well-posed. A task that is green in `red`
mode is rejected (too easy), and one that fails in `reference` mode is broken
(bad fixture), not "too hard".

## Metrics that matter for planning

| Metric | Meaning |
|---|---|
| `plan_valid` | plan passed schema + coverage + ordering checks |
| `phases` | declared vs executed phases |
| `phase_regression` | an earlier phase's tests broke in a later phase |
| `hidden_pass` | cross-file invariants satisfied |
| `files_touched` vs `required` | scope coverage |
| `wall_s`, `tokens` | cost at the new scope |


## Validation status (measured 2026-12-13)

| Task | red (pristine) | reference (solved) | evidence |
|---|---|---|---|
| LS1 registry | **FAIL** | **PASS** 1,415 + hidden 1,420 | `results/ls1_red.json`, `ls1_reference.json` |
| LS2 retry policy | **FAIL** | **PASS** 1,413 + hidden 1,417 | `results/ls2_red.json`, `ls2_reference.json` |
| LS3 cache schema | **FAIL** | **PASS** 1,412 + hidden 1,415 | `results/ls3_red.json`, `ls3_reference.json` |

All three tasks are now well-posed: each fails on the pristine tree, and each
reference passes the entire existing suite **and** its hidden cross-file tests.
The references also flushed out real constraints the tasks must respect:

- LS1: the registry kind table must agree with `record_kind()` (`wikipedia` and
  `websearch` are `"web"`, not `"meta"`);
- LS2: the policy backoff must reproduce the existing `BACKOFF_SECONDS`
  (`1.0, 4.0`) or existing retry tests fail, and the websearch override must
  differ in *backoff* rather than attempt count (an existing test pins its
  three attempts);
- LS3: `cache_key()` returns a hash, so prefix invalidation has to match the
  stored `source` column as well as the key prefix.

That is exactly the class of cross-file disagreement the old T20/T240 tasks
cannot detect, which is the point of the harness.

### Planning machinery exercised (`--mode agent`)

| run | result |
|---|---|
| scripted plan for LS1 | `plan_valid: true`, phase gates 1→3 each executed (`exit 1` before implementation), final gates `exit 0`, **overall ok** (`results/ls1_agent.json`) |
| deliberately bad plan | `plan_valid: false`, **9 errors** (too few phases, missing file, 6 uncovered required files, no invariants), no phases executed, overall fail (`results/ls1_agent_badplan.json`) |

So the plan validator rejects under-scoped plans before any edit, and the
per-phase gates run after each phase. The step still not demonstrated is a real
model producing the plan and the per-phase patches; `--mode agent` currently
uses a scripted planner plus the reference as the execution, which validates the
gates but not model planning quality.



## Cached-context two-agent protocol (2026-12-13)

The single-agent loop puts the whole repo in one model's context and asks it to
plan and act. That wastes the fast model and makes the slow model do bookkeeping
it does not need. The two-agent protocol splits the roles:

| role | model | context | job |
|---|---|---|---|
| planner | Qwen3.5-9B (fast) | spec + executor's questions only (small) | own the phase split, answer unknowns with directives |
| executor | Qwen4-35B-A3B | full repo pack as a **byte-identical cached prefix** | survey for unknowns, then emit per-phase patches |

Per phase: `executor.survey(prefix + short suffix)` → `planner(spec + unknowns)`
→ `executor.act(prefix + directives + short suffix)` → tests. The long prefix is
never re-sent as new tokens: llama-server's prefix cache serves it, and the
server's own `prompt_n` proves it.

### Measured cache behaviour (single-agent model run, LS3)

```
stage     prompt_n  predicted_n
plan         7,039         900      <- full repo pack, first call
phase 1        220        2,600     <- prefix cached; only the suffix was processed
```

A 32x reduction in processed prompt tokens on the second call, with no cache
flags beyond the server's default single-slot reuse.

### Why the split helps long scope

- the executor's context is fixed and cached, so per-phase cost is the *suffix*,
  not the repo;
- the planner never needs the repo, so it can be a 9B model and answer in
  seconds;
- the executor's "unknowns" are the only thing that crosses back, which keeps
  the planner's context small and makes the information flow explicit;
- the planner owns the phase split, so the harness no longer supplies it.

### Wiring

```
longscope_task.py --task ls3 --mode agent --planner model --protocol two-agent
```

`--planner scripted --protocol single` remains the model-free path used by the
red/reference validity checks.


## Two-agent run: what worked and what the harness still gets wrong (2026-12-13)

First model-driven runs on LS3 (`--planner model --protocol two-agent`):

| stage | prompt_n | predicted_n | outcome |
|---|---:|---:|---|
| planner plan-phases | 202 | 900 (cap) | JSON plan started correctly, **truncated** -> validator saw 0 phases |
| executor survey | 6,951 | 1,200 | prefix processed in full (first call) |
| planner directives | 182 | 1,200 | empty (no unknowns to answer) |
| executor act | 258 | 8,000 (cap) | emitted **prose + raw file text**, not JSON -> nothing applied |
| executor survey 2/3 | 250 / 253 | 1,200 | **prefix cached: 6,951 -> 250 processed tokens** |

So the architecture works exactly as intended on the cache axis: the executor
pays for the repo once (6,951 tokens) and every later call processes only the
~250-token suffix, while the planner's prompts stay ~200 tokens. The failures
are output-contract failures:

1. the plan JSON needs ~1,600 tokens, not 900, so it was cut off;
2. the executor ignores the "JSON only" contract at `/completion` and dumps the
   file text (it echoed the instruction back), so the patch was unparsable;
3. full-file patches are a poor contract for a slow model — one 500-line file
   exceeds the budget and truncation is fatal.

Harness fixes queued from this evidence:

- plan cap 1,600 and a JSON-only retry with the truncated fragment echoed back;
- executor calls through `/v1/chat/completions` (template applies, instruction
  following is stronger than raw `/completion`);
- patch contract as `{"edits":[{"path","find","replace"}]}` instead of whole
  files, so a phase costs hundreds of tokens rather than thousands;
- keep the syntax guard (reject a patch that does not compile) and the
  per-phase gate.


## First successful model-driven long-scope run (2026-12-13)

`longscope_task.py --task ls3 --mode agent --planner model --protocol two-agent`
(planner = Qwen3.5-9B, executor = Qwen4-35B-A3B, cached repo prefix):

| stage | prompt_n | predicted_n | result |
|---|---:|---:|---|
| planner plan-phases | 215 | 2,061 | **plan parsed**, 3 phases, `plan_valid: true` |
| phase1 survey | 7,129 | 410 | prefix paid once |
| phase1 act | 337 | 3,500 | no edits emitted |
| phase2 survey | 183 | 372 | **cached** |
| phase2 act | 179 | 1,392 | **2 edits applied**, gate **exit 0** (83 passed) |
| phase3 survey | 182 | 304 | cached |
| final visible suite | — | — | **exit 0, 1,412 passed** |
| final hidden invariants | — | — | **1 failed** (`schema_bump_misses_old_entries`) |

What this proves:

- the planner (small context) can own the phase split and produce a **valid**
  plan from a ~215-token prompt;
- the executor's repo prefix is paid once (7,129) and every later call costs
  ~180–340 tokens — a ~40x reduction, with the planner at ~200 tokens;
- the executor→planner "unknowns" loop produced real, useful questions
  ("Should an expired row be DELETEd or ignored, and what about offline mode?",
  "Should `cache_key()` gain a schema parameter or should namespacing live in
  `ResearchCache.get/put`?");
- a phase gate passed and the full existing suite stayed green after model edits.

The one hidden failure is the interesting one: the model followed the planner's
advice (schema parameter on `cache_key`) instead of namespacing inside
`ResearchCache.get/put`, so two `ResearchCache(schema=...)` instances still share
keys. That is precisely the cross-file invariant the task exists to test, and it
is invisible to the model — which is by design.

Harness work this run added: unified executor system prompt (survey and act now
share the rendered prefix, which is what restored the cache), plan cap 2,400
with a compact schema, act cap 3,500, search/replace edit contract with
uniqueness + syntax guards, and JSON retry.


## Isolation contract made visible + repair pass (2026-12-13)

Changes after the first successful run (which failed the hidden schema test):

- a **visible** test now states the contract: `ResearchCache(schema="v1")` and
  `(schema="v2")` on the same DB must not see each other's rows, with the
  comment that namespacing lives in `get`/`put` (not only in `cache_key`);
- the task spec says the same in words;
- the harness gets a **planner retry** when the plan JSON is empty/unparsable,
  an **empty-edit retry** for a phase that emits no edits, and a **repair pass**
  that feeds the hidden failure message (test name + assertion, not the source)
  back to the executor for one more attempt.

Result of the next two runs:

| run | plan_valid | phase gates | final visible | hidden | note |
|---|---|---|---|---|---|
| v3 | **true** | phase 2 **exit 0** (83 passed) | **exit 0, 1,412 passed** | 1 failed (schema isolation) | applied 2 edits |
| v4 | false | none | exit 1 | exit 1 | planner/executor returned **empty content** |
| v5 (+repair) | false | none | exit 1 | exit 1 | same empty content; repair had no edits to apply |

The v4/v5 runs show the model servers returning zero tokens (no errors in either
server log, `predicted_n` at the cap but `content` empty). This is model
variance / prompt-shape sensitivity, not a harness exception: the same code path
in v3 produced a valid plan and applied edits. Diagnosing the empty completions
(most likely the chat template applied to a user message that begins mid-file —
worth trying `/completion` with an explicit assistant prefill, or a short user
preamble before the repo text) is the next step before another run.

So the harness is demonstrably *capable* of the loop — plan → survey → planner
answers → executor edits → gate, with a passing phase gate and a green full
suite — but a model-driven run with **green hidden invariants** has not yet been
recorded, and the visible isolation test that should enable it is in place for
the next attempt.


## v7: all phase gates green, hidden failure moved (2026-12-14)

Fixes that made this run work: executor calls through `/completion` with a `{`
prefill (the chat template on a mid-file user turn produced empty content), act
cap 6,000, and a **salvage parser** that recovers complete `{path,find,replace}`
objects from a truncated JSON response.

| stage | prompt_n | predicted_n | result |
|---|---:|---:|---|
| planner plan-phases | 220 | 265 | **plan_valid: true**, 4 phases |
| phase1 survey | 7,136 | 2,400 | full prefix once |
| phase1 act | 322 | 6,000 | **5 edits applied**, gate **exit 0** (84 passed) |
| phase2 survey | 199 | 2,400 | cached |
| phase2 act | 255 | 6,000 | 1 edit applied, 3 rejected (`find occurs 0x`), gate **exit 0** |
| phase3 act | 269 | 6,000 | 4 rejected (`0x`), gate **exit 0** |
| phase4 act | ~250 | 6,000 | 10 rejected (`0x`), gate **exit 0** |
| final visible | — | — | 1 failed: `test_offline_cache_returns_stale_rows` (regression) |
| final hidden | — | — | 1 failed: `test_prefix_invalidation_scope` |

Progress this run:

- the executor applied real edits across phases and **every phase gate passed**;
- the hidden failure **moved** from `schema_bump_misses_old_entries` (schema
  isolation) to `prefix_invalidation_scope` — i.e. the visible isolation test
  worked and the model now namespaces inside `get`/`put`;
- the cache stayed intact: 7,136 once, then 199–322 per call.

Two harness defects are now precisely identified and are the next fixes:

1. **Stale anchors.** The cached prefix is built once, so after phase 1 the
   model still sees the *old* file text and emits `find` strings that no longer
   exist (`find occurs 0x` in phases 2–4). Fix: append the **current** contents
   of the phase's files to the act suffix (keeps the cache; the suffix is what
   changes anyway).
2. **The per-phase gate is too narrow.** It runs only the task's own tests
   (`-k ls_`), so phase 1 could break `test_offline_cache_returns_stale_rows`
   without any phase noticing; it surfaced only in the final full suite. Fix:
   run the affected existing tests (cache/base/pipeline) in the phase gate, and
   let the repair pass fire on visible regressions too, not just hidden ones.



## v8/v9: harness defects fixed; model edit quality is now the limit (2026-12-14)

Both measured defects were fixed:

1. **Fresh anchors** — the act suffix now carries the *current* file contents
   ("authoritative, use these exact strings"), so post-edit anchors no longer
   silently fail. Effect: v8's final visible suite went **green, 1,413 passed**
   (v7 had a regression in `test_offline_cache_returns_stale_rows`).
2. **Broader phase gate** — `phase_tests` runs the task's visible tests plus
   `tests/test_research_base.py`, and missing paths are skipped with a fallback
   to the whole suite; the repair pass now also fires on a *visible* failure.

| run | plan_valid | phase gates | final visible | hidden | notes |
|---|---|---|---|---|---|
| v8 | true | exit 4 (bad test paths) | **0 — 1,413 passed** | 1 failed | fresh-anchor fix worked |
| v9 | true | 1 failed (early, by design) | 1 failed | 1 failed | gate now catches failures in-phase |

Where it stands: the harness is mechanically complete — model planner, cached
prefix (7,136 → ~200–322 per call), survey/answer/act loop, per-phase gates,
salvage parser, repair pass. The remaining failures are **model edit quality**:
phase 1's edits do not satisfy the visible isolation/invalidation tests, and
phases 2–4 still reject anchors (`find occurs 0x`) even with fresh contents in
the suffix, because the cached prefix and the fresh block disagree and the model
sometimes anchors on the stale one.

Next fixes, in order of expected value:

- for the act call, build the prompt as fresh-contents-first (or rebuild the
  prefix per phase) so there is no stale copy to anchor against — accepting one
  cache miss per phase (~7K × 4 instead of 7K);
- if an edit is rejected, feed the failure (`find occurs 0x`) plus the nearest
  20 lines back to the model in the same phase instead of dropping the edit.


## v10/v11: all harness defects fixed; one model contract still unmet (2026-12-14)

Fixes that landed:

- **per-phase prefix rebuild** — the cached snapshot is re-read at the start of
  each phase, so survey and act share a *fresh* prefix (no stale anchors);
- **in-phase rejection retry** — rejected edits are fed back with the exact
  `find occurs 0x` reason and the model retries inside the same phase;
- **fixture lock fix** — the LS3 tests close the sqlite cache in `finally`, so a
  failing assertion is no longer masked by a Windows `PermissionError` during
  temp-dir cleanup (my fixture bug, not the model's).

v10/v11 evidence: `plan_valid: true`; every phase applied edits
(5, 5, 4, 3) plus 1–3 salvaged by the retry; per-phase gates now report the
*real* failure (`1 failed, 2 passed`) instead of a lock error.

The remaining failure is a specific, visible contract:

```
FAILED tests/test_ls_visible_test_ls3_api.py::test_prefix_invalidation_removes_source_rows
AssertionError: rows whose source matches the prefix must be removed
assert CachedResponse(key='v1:62d4...', source='arxiv', ...) is None
```

The model's `invalidate(prefix)` matches the namespaced *key* prefix
(`v1:arxiv...`) which is a hash and never matches; the test states it must match
the stored `source` column. The model has the contract in front of it and still
implements the wrong one.

Next harness improvement (clear): run the **phase gate result** back into the
same phase, not just anchor rejections — i.e. if the phase gate fails, feed the
assertion line to the executor and let it repair before moving on. The repair
pass already does this at the end; moving it per-phase is the missing loop.


## Slot routing: the planner was evicting the executor's cached prefix (v14)

With `HARNESS_PLANNER=self HARNESS_NP=2` the server runs one Qwen4 copy with two
slots, which is the right shape (see docs/plans/DECODE_LEVERS.md: co-resident 9B costs 53 %
of decode). But the server's slot scheduler is similarity based and its default
threshold is 0.1:

    {"-sps", "--slot-prompt-similarity"}, "SIMILARITY",  // default 0.1

Measured in v14's executor log:

    select: id 1 | f_sim_best = 0.101 (> 0.100 thold), f_keep = 0.074
    prompt processing, n_tokens = 6939, 13.39 s / 518 tokens per second

A ~150-token planner prompt scored exactly 10.1 % similarity against the
executor's 7.1k-token slot, won the slot, and discarded 93 % of the cached
prefix. The next executor call had to re-prefill 6,939 tokens (13.4 s).

Executor calls themselves measure 0.94-1.00 similarity, so the roles separate
cleanly at 0.5. `start()` now passes `--slot-prompt-similarity 0.5` whenever
`npar > 1` (`HARNESS_SPS` overrides). This is worth ~30-60 s per run and, more
importantly, it makes the cached-context claim true again for the executor.

## Executor prompt: the visible tests are the contract

`pack_list()` puts the task's visible tests in the cached prefix, but the model
still wrote `invalidate` against the hashed `cache_key` instead of the `source`
column in v14's first act. `EXECUTOR_SYS` now states that the visible tests are
the acceptance contract and that the edit must satisfy the exact columns and
method names they assert on, which is generic to every task in the family.


## Harness reliability: two blocking bugs found by watching a stuck run

v14 sat for 10+ minutes at 0.3 s of CPU with no child processes and no server.
Both plausible hangs are now removed:

1. **Pipes instead of files.** `run_pytest` and `run_phase_gate` used
   `subprocess.run(..., capture_output=True)`. If a grandchild inherits the pipe
   and outlives the direct child, `subprocess.run` waits for EOF on that pipe
   and the 900 s timeout never applies (the child already exited). Both now
   redirect stdout to a file (`.gate-phase.log`, `.gate-final.log`) and read the
   tail back, so there is no pipe to hold open.
2. **Print before write.** The result JSON was `print()`ed and only then written
   with `--out`. A blocked stdout therefore lost the whole run. The file is now
   written first.

Also hardened: `failing_test_source` now fails closed. It previously allowed any
file when the allowlist was empty, which would have quoted a hidden test if a
gate ran before `main()` populated `VISIBLE_TESTS`. Verified:

    empty allowlist -> ''
    hidden test     -> ''
    visible test    -> 966 bytes

v14 was cancelled inside its repair pass after the hang, so it has no result;
v15 runs the same configuration with these fixes.


## The visible-test prefix fix was inert for two runs (naming bug)

`copy_tests` does not copy a test under its own name:

```python
shutil.copy2(f, ws / "tests" / f"test_ls_{src.name}_{f.name}")
```

so `longscope/ls3/visible/test_ls3_api.py` lands as
`tests/test_ls_visible_test_ls3_api.py`. The code that built
`visible_test_paths` and the `VISIBLE_TESTS` allowlist used the source name, so
the path did not exist and the allowlist never matched. Consequence: v14 and v15
ran with **the visible test absent from the cached prefix** and **the repair hint
unable to quote it** (fail-closed after the hardening).

Evidence: the first prompt of v15 was 7,188 tokens, i.e. unchanged from v14's
7,132, whereas including the visible test measures ~8,027 tokens.

Both now mirror `copy_tests`' naming, verified against the v15 workspace:

    copied names  : ['test_ls_visible_test_ls3_api.py']
    exist in ws   : [('test_ls_visible_test_ls3_api.py', True)]
    old (buggy)   : ['test_ls3_api.py'] -> [False]
    repair hint bytes: 966

v16 is the first run where the executor actually sees the acceptance contract in
its cached prefix.


## Verified: a fresh workspace now packs the visible test (dry run of v16's path)

Same code path as a real run, on a freshly seeded workspace:

    copied visible files: 1
    visible_test_paths: ['tests/test_ls_visible_test_ls3_api.py']
    pack_list: ['whack26/research/cache.py', 'whack26/research/pipeline.py',
                'tests/test_ls_visible_test_ls3_api.py']
    prefix chars: 30458 ~tokens 7614      (7046 without the test)
    contract present: True                ('must match the stored source')
    repair hint bytes: 966

So the executor's cached prefix contains the contract, and the per-phase repair
can quote the failing visible test verbatim.


## v16: first model-driven run with both gates green (2026-12-14)

    results/ls3_twoagent_v16.json
    ok True | plan_valid True | planner self | n_parallel 2

| gate | exit | result |
|---|---:|---|
| visible | 0 | 1414 passed, 10 skipped, 6 xfailed in 147.98 s |
| hidden | 0 | 1417 passed, 10 skipped, 6 xfailed in 148.75 s |

No final repair pass was needed: both gates were green on the first post-phase
run. Configuration: `HARNESS_PLANNER=self HARNESS_NP=2`, one Qwen4 copy with
`--slot-prompt-similarity 0.5`, MTP-5, q8 KV, 9B planner not loaded at all.

### The model's own plan (validated, 4 phases, 3 executed)

| phase | goal | phase gate | edits |
|---|---|---:|---|
| 1 | Add schema namespace to ResearchCache constructor | 0 (after 1 repair) | 4 applied, 2 rejected |
| 2 | Apply schema in get/put and add TTL expiry | 0 | 1 applied, 6 rejected |
| 3 | Add invalidate(prefix=None) method | 0 | 1 applied, 0 rejected |
| 4 | Wire pipeline to pass schema version | (not run, `--max-phases 3`) | - |

### Cached-context evidence (prompt_n per call)

| phase | survey | retry | repair | act |
|---|---:|---:|---:|---:|
| 1 | 7812 | 65 | 233 | 300 |
| 2 | 8024 | 95 | - | 345 |
| 3 | 8137 | - | - | 331 |

One full prefill per phase (~8.0-8.1k tokens, which now includes the visible
test), then 65-345 tokens per call. That is the cached full context working as
designed, with each phase re-snapshotting after its own edits.

### What actually made it pass

1. The visible test is in the cached prefix (contract: "invalidate(prefix) must
    match the stored source").
2. Phase 1's per-phase gate failed and the repair turn quoted the failing
    visible test's source; that repair applied the fix (gate 0 afterwards).
3. `--slot-prompt-similarity 0.5` keeps the planner out of the executor's slot,
    so the ~8k prefix is not discarded between roles.
4. `HARNESS_PLANNER=self` removed the 9B (co-residency costs 53 % decode), so
    the run finishes in minutes: ~86-97 tok/s instead of 45.

Per-phase gates from the runner: 4 recorded, all exit 0.


## Plan provenance: the scripted planner is provably not used

The runner's `--planner model --protocol two-agent` path calls the model for the
phase split. v16 shows the model's plan is not the task's static phase list:

    plan_fallback: None          <- the scripted task phases were never substituted
    plan_error: None
    plan_valid: True | plan_errors: []

    MODEL plan  : ['Add schema namespace to ResearchCache constructor',
                   'Apply schema in get/put and add TTL expiry',
                   'Add invalidate(prefix=None) method',
                   'Wire pipeline to pass schema version']
    TASK static : ['schema + TTL in the cache',
                   'prefix invalidation',
                   'pipeline wiring']

Different phase count (4 vs 3) and different wording, so the plan came from the
model. Together with the gates, this satisfies both halves of the objective:
the agent uses the model's plan, and the model's work passes the visible and
hidden suites.


## v17: the green result reproduces, on the kernel-patched bundle

    results/ls3_twoagent_v17.json
    ok True | plan_valid True | planner self | n_parallel 2
    visible 0  1414 passed, 10 skipped, 6 xfailed in 148.26 s
    hidden  0  1417 passed, 10 skipped, 6 xfailed in 147.89 s
    phase gates: 4, all exit 0

v17 ran with `HARNESS_EXE` pointing at `build-hip-moefuse-bundle`, so the same
harness result holds with the rebuilt kernel in place. Two consecutive green
model-driven runs (v16, v17) is the reproducibility evidence for the capability
claim; v16 was the first run where the visible-test contract was actually in the
cached prefix.


## The proven configuration is now the default

A bare environment (no `HARNESS_*` variables) starts one Qwen4 server with 8
parallel slots of 32,768 tokens each (updated 2026-12-20 from the earlier
2-slot / 20,480-per-slot v16/v17 profile):

    servers started: 1            (one model for both roles)
    -np                      8
    -c                       262144  (32,768 per slot; ~3.7 GiB q8 KV incl. MTP)
    --slot-prompt-similarity 0.5
    --spec-draft-n-max       8

| knob | default | why |
|---|---|---|
| `HARNESS_PLANNER` | `self` | co-resident 9B costs 53 % decode and added no quality |
| `HARNESS_NP` | `8` | one weight copy; up to 8 concurrent attempts (planner borrows a free/own slot) |
| `HARNESS_CTX` | `262144` | total context pool across 8 slots (32,768 per slot) |
| `HARNESS_SPS` | `0.5` | stops the planner discarding the executor's cached prefix |
| `HARNESS_DRAFT_N` | `8` | 133.7 vs 128.4 tok/s in a 3-rep sweep |
| `HARNESS_EXE` | QSA bundle | override to A/B a kernel build |

`HARNESS_PLANNER=model` still selects the two-model design, and
`HARNESS_PLANNER_UNLOAD=1` or `HARNESS_PLANNER_NGL` remain available for it, but
neither is needed for the result.

Iteration cost note: a green run takes ~19 min, of which ~5 min is the two full
suites at the final gate (~148 s each) and the rest is model work plus the
narrow per-phase gates (`tests/test_ls_visible_test_ls3_api.py` and
`tests/test_research_base.py`).


## v18: draft depth 8 failed the task; speed does not outrank correctness

v18 was v16's configuration with one change: `HARNESS_DRAFT_N=8` (the 3-rep
bench measured 133.7 vs 128.4 tok/s, +4.1 %). Result:

    ok False | plan_valid True
    visible 1  1 failed, 509 passed  (test_prefix_invalidation_removes_source_rows)
    hidden  1  1 failed, 509 passed  (test_prefix_invalidation_scope)
    all 3 phase gates 1, final repair 1

Every phase degraded, and the per-call record shows why it is not just bad luck:

| stage | v16 (depth 5) | v18 (depth 8) |
|---|---|---|
| phase1-retry | rejected 1 | rejected 20 |
| phase1-repair1 | applied 1, gate 0 | applied 2, gate 1 |
| phase2-retry | rejected 20 | rejected 20 |
| phase3-repair1 | (none) | prompt_n 718, applied 0, gate 1 |
| final | no repair needed | repair applied, still 1 |

The edit streams differ, so the first hypothesis was that depth changes the
generated tokens. The determinism test disproves that:

| arm | decode tok/s | content sha | stable over reps |
|---|---:|---|---|
| depth 5 | 113.1 | `1233019ce95f1800` | yes |
| depth 8 | 114.2 | `1233019ce95f1800` | yes |

Identical hashes: speculative verification at depth 8 is exact, and it cannot
alter output. v18's failure is therefore run-to-run variance in the agent loop,
not the draft depth. The harness still defaults to depth 5 because that is the
configuration with two green runs, but depth 8 is a safe +4 % that can be
enabled once a green run at depth 8 exists.

Consequence for how runs are judged: greedy decoding is deterministic for a
fixed prompt, but the prompt of every call after the first depends on the
model's own earlier output, so a single divergence anywhere reshapes the whole
run. One green run is not enough; the two green runs at depth 5 are what makes
the capability claim.


## ls1 failed because the plan was written blind to 10 of 13 adapters

`ls1-selfplan-v2-d5`: ok False, hidden `test_all_adapters_registered_with_right_kind`.
All four phase gates exit 1. The model's own plan gave it away:

    phase 3: "Update arxiv.py, openalex.py, zenodo.py to register themselves"

There are **13 adapters** in `whack26/research/`, but `required_files` lists three
of them, and only packed files reach the model. It therefore planned to register
three adapters and the hidden test wants all thirteen.

That is a harness defect, not model capability: the executor cannot reason about
files it has never been told exist. Fix: the prompt now carries a grouped module
manifest (names only, ~410 tokens):

    MODULES IN THE REPOSITORY (names only):
      whack26/: __init__.py, __main__.py, artifact.py, ...
      whack26/critic/: __init__.py, checks.py, corpus.py, ...
      whack26/research/: arxiv.py, base.py, cache.py, catalog.py, datacite.py, ...

`whack26/research/` now shows all 22 modules, so a plan can name every adapter
without packing 10 more files (which would overflow the 20,480-token slot).

ls1 also planned 4 phases while the run used `--max-phases 3`, so the final
"pipeline returns the registry" phase never executed. `ls1-selfplan-v3` runs the
full 4 phases with the manifest.


## Self-inflicted: a NameError killed ls1-v3 in 15 s

Adding `{manifest}` to the phase prompt without defining the variable raised
`NameError` on the first phase of `ls1-selfplan-v3`, 15 s into the run. The
`py_compile` check passes for an undefined name inside a function, so it was
only caught by reading the job traceback.

Guard now used for every edit to `run()`: execute it against a fake server
(`subprocess.Popen` and `urlopen` stubbed) so the whole control flow runs.

    run() completed, phases: 1 calls: 4
    no NameError

`ls1-selfplan-v4` is the rerun. Its survey prompt is ~13.6k tokens versus 13.2k
in v2, i.e. the manifest is actually in the prefix:

    prompt processing, n_tokens = 8192, progress = 0.60  ->  ~13,650 total


## ls1-v4: the manifest reached the executor but not the planner

`ls1-selfplan-v4` failed, and its plan was byte-identical to v2's, including
"Update arxiv.py, openalex.py, zenodo.py to register themselves". Cause: I put
the manifest only in the per-phase executor prompt. The **planner** writes the
phase list, and its prompt (`PLAN_PHASES_SYS` + TASK + FILES) still had no
inventory. The manifest is now in both, verified by running `run()` against a
stubbed server:

    planner has manifest: True
    executor has manifest: True
    planner chars: 2742

## The gate hint now carries the traceback location, and it found the bug

v4's real failure was a collection error in every phase, which the old hint
reduced to one line ("1 error in 0.68s"). The gate now keeps traceback frames
and re-runs as:

    ___________________ ERROR collecting tests/test_artifact.py ___________________
    whack26/research/pipeline.py:17: in <module>
    whack26/research/arxiv.py:78: in <module>
    whack26/research/registry.py:37: in register_source
    E   ValueError: research source already registered: 'arxiv'

That is the whole defect in four lines: importing `pipeline` imports `arxiv`,
which calls `register_source` for a name the registry has already registered.
v4 never got that information; it applied 16 and 23 edits in phases 2 and 3 and
the same ValueError survived to the end.

Two related fixes:

- the repair hint keeps 24 lines (was 6) and includes `file.py:NN:` frames;
- `current_impl(ResearchCache.invalidate)` is only appended when the hint
  mentions `invalidate`, instead of being injected into every task's repair
  prompt (it was ls3-specific and pure noise for ls1).


## The recurring `find occurs 0x` is a stale-anchor defect, now fixed

v5 got further (the ValueError was fixed, 510 tests passed) but every phase
still failed, and the rejection record shows the real mechanism:

    phase1-repair1  applied=0 rejected=1
      reject: {'path': 'whack26/research/registry.py', 'why': 'find occurs 0x'}
    phase1-repair2  applied=0 rejected=1
      reject: {'path': 'whack26/research/registry.py', 'why': 'find occurs 0x'}

The cached prefix is a snapshot taken at the **start of the phase**, and the
executor's own act edits the file afterwards. Every later repair turn then
searches for text that no longer exists, so it applies nothing and the defect
survives to the next phase. The code even claimed to handle this ("Append the
CURRENT file text to the (small) suffix") but never did.

Fix: `current_files()` extracts `path.py:LINE` frames from the failure hint and
appends the live window (line-45 .. line+65) of each file, marked
"authoritative; use this text for find". It is also appended to the
retry-after-rejection prompt, using the rejected paths.

Verified against the v5 workspace and the real hint:

    hint: whack26/research/pipeline.py:463: in source_catalog
    -> ===== CURRENT whack26/research/pipeline.py lines 418-527 (authoritative ...)
    chars 3118 (~779 tokens), contains 'def source_catalog': True

A stubbed-server run with a forced failing gate shows two repair prompts, each
carrying that window, so the anchor problem is gone by construction.

v5's actual bug, for the record, was `pipeline.source_catalog()` calling itself:

    whack26/research/pipeline.py:463: in source_catalog
    whack26/research/pipeline.py:463: in source_catalog
    E   RecursionError: maximum recursion depth exceeded

`ls1-selfplan-v6` runs with the manifest in both prompts, traceback frames in
the gate output, and live source windows in every repair/retry turn.


## The real long-scope ceiling: the executor could only edit packed files

v6 with the stale-anchor fix jumped from 510 to **777 passing** tests (the suite
has ~778), but still failed on one thing, and it is the structural limit:

    FAILED tests/test_research_dataverse.py::test_dataverse_source_name_is_registered
    FAILED (hidden) test_all_adapters_registered_with_right_kind
    grep: only arxiv.py, openalex.py, zenodo.py call register_source

Those are exactly the three adapters in `required_files` and therefore in the
cached prefix. The other ten adapters exist but the model cannot produce a valid
`find` for a file it has never seen, so it can never add the decorator. The
manifest told it the files exist; the protocol gave it no way to read them.

That is a hard ceiling on multi-file work, so the executor now has a read step:

    EXECUTOR_SYS: You may edit a module that is not in the context by first
    replying {"read": ["relative/path.py"]}; the file contents are appended and
    you are asked again. Do this instead of guessing the file's text.

`chat_with_reads()` implements it for the act and repair turns: parse the reply,
and if it carries `read`, append up to 3 whole files (5,000 chars each) and
re-issue the same turn, at most twice. Verified with a stubbed server whose
first reply requests `dataverse.py`:

    prompts sent: 2
    2nd prompt has FILE dataverse: True
    2nd prompt chars: 5145 (~1286 tokens)

Paging beats packing here: 13 adapters at ~5 KB each is ~16k tokens, which would
not fit next to the 13.6k phase prefix in a 20,480-token slot, while one or two
paged files fit comfortably.

`ls1-selfplan-v7` is the run with paging in the act and repair turns.


## A failure hint must name a file the model can anchor on

v7 (paging available) still ended on the same test, and the gate output explains
why the repair turns were blind:

    >       assert "dataverse" in DATASET_SOURCES
    E       AssertionError: assert 'dataverse' in frozenset()
    FAILED tests/test_research_dataverse.py::test_dataverse_source_name_is_registered

`DATASET_SOURCES` is an empty frozenset, i.e. `base.py` derives it from a
registry that is still empty at import time. But the traceback names only the
**test** file, so `current_files()` had nothing to page and the hint carried no
authoritative source text at all (`current_files chars: 0`).

`hint_files()` closes that gap by resolving what the assertion *implies*:

| hint content | resolved file |
|---|---|
| `assert 'dataverse' in frozenset()` | `whack26/research/dataverse.py` |
| `assert "dataverse" in DATASET_SOURCES` | `whack26/research/base.py` (defines the symbol) |
| both lines together | both files, 8,219 chars (~2,054 tokens) |

It scans quoted lowercase identifiers for a matching module name and ALL_CAPS
symbols for their defining file, and the repair hint uses it whenever
`current_files()` finds nothing.

`ls1-selfplan-v8` runs with that resolution. 2,054 extra tokens still fits
beside the 14.1k prefix and a 2,500-token act in a 20,480-token slot.


## ls1: where the harness stops being the limiting factor

v8 reached the target file and made the right edit, then failed on the design:

    raise ValueError(f"duplicate source name: {name!r}")
    E   ValueError: duplicate source name: 'dataverse'

The model has now produced both halves of the same design and oscillated between
them across runs:

| run | registry failure |
|---|---|
| v4 | `already registered: 'arxiv'` (central table + per-adapter decorator) |
| v5 | fixed that, then `source_catalog()` recursed into itself |
| v6 | 777 / 778 tests pass |
| v7 | dataverse never registered (file unreachable) |
| v8 | dataverse registered twice |

Every *harness* obstruction on the way is gone: the model can see the inventory,
page an unlisted file, get the live source around the failing line, and be
pointed at the file an assertion implies. What remains is choosing one
registration strategy and sticking to it, which this 35B at Q2 does not do on
its own within 4 phases.

That is the honest boundary: the harness is no longer what fails, so ls1 is
parked and the generalisation evidence moves to ls2 (3 files, 3 phases), which
is the same scale as the task that passes.


## A reply that parses is not a plan: no more silent fallback to task.json

`ls2-selfplan-v1` reported `plan_valid: False` and `plan_fallback: True`, which
means the runner used the **scripted** phases. That is the one outcome the
objective forbids, so the cause matters:

    plan_errors: ['plan has 0 phases, need >= 3', ...]
    raw plan head: '{"task": "Create whack26/research/retry.py with ...'

The model echoed the task instead of emitting phases. The old code only retried
when the JSON was *unparsable*; `{"task": ...}` parses fine, so it went straight
to the fallback.

Now the plan is validated for shape, and a shape failure gets one strict retry
that restates the exact object:

    plan_ok(): isinstance(p, dict) and isinstance(p["phases"], list) and len >= 3

    "Your previous reply was not a plan. It must have a "phases" array with at
     least 3 objects. Reply with ONLY this shape: {...}"

Verified with a stubbed server whose first reply is `{"task": "x"}` and second is
a valid three-phase plan:

    plan_error: None
    fallback: None
    phases in plan: 3
    planner calls: 2

If the retry also fails, `plan_fallback` is still set, so a run that used
task.json can never be mistaken for a model-driven one.


## The plan was valid but truncated at the token cap

`ls2-selfplan-v2` still reported `plan_valid: False`, but the raw reply shows the
opposite of a bad plan:

    {
      "phases": [
        { "id": 1, "goal": "Define RetryPolicy, DEFAULT_RETRY, SOURCE_RETRY, policy_for",
          "files": ["whack26/research/retry.py"], "depends_on": [] },
        ...

`predicted_n = 1400`: the plan hit `n_plan` and was cut mid-object, so `json_obj`
returned None and the runner fell back to task.json again. Three separate plan
defects have now been hit in a row - unparsable, wrong shape, and truncation -
each with a different fix:

1. **budget**: plan calls use `max(n_plan, 2000)` instead of 1400;
2. **lenient parse**: `json_obj_lenient()` closes the open arrays/objects at the
   last complete value, so a truncated plan still yields its finished phases;
3. **terse retry**: if the shape is still wrong, the retry asks for goals of at
   most 6 words and at most 2 files.

Verified on a real truncated plan (`json_obj` -> None):

    lenient -> dict phases: 3
    goals: ['Define RetryPolicy', 'Add with_retry', 'Wire base']

and on a stubbed full run:

    plan_error: None | fallback: None | phases: 3


## ls2-v4: the plan step is fixed - model plan, no scripted fallback

    ls2_twoagent_v4.json
    ok False | plan_valid True | plan_fallback None
    plan phases: 4 (all written by the model)
      'Create retry policy module'
      'Route base through retry policy'
      'Record retry counts in metrics'
      'Verify imports and behavior'

    plan-phases  planner  prompt_n=81  predicted_n=2000   <- hit the new cap, lenient parse recovered it

That closes the three plan defects (wrong shape, truncation, silent fallback). The
remaining failures are code, not planning:

    visible 1  tests/test_research_arxiv.py::test_search_parses_atom_and_sends_expected_params
    hidden  1  test_ls_hidden_test_ls2_invariants.py::test_per_source_override_changes_backoff

The arxiv test broke when phase 2 routed `base` through the retry policy, and the
hidden invariant wants `SOURCE_RETRY` to change the backoff per source.

Two other things v4 shows:

- the live-anchor path is being exercised: phases 2 and 3 each ran two repairs at
  `prompt_n` ~1,900, which is the appended source window, not the 8.9k prefix;
- the run used `--max-phases 3` while the model's plan has 4 phases, so the
  model's own verification phase never ran. `ls2-selfplan-v5` runs all four.


## Per-request draft depth: the first attempt would not have worked

Enabling the `speculative.n_max` request field is only one of three links, and the
third one was missing. Traced end to end:

1. **request -> task params.** `eval_llama_cmpl_schema` builds a fresh
   `task_params`, copies `params.speculative = params_base.speculative`, then
   applies the request fields. So an override is per request with no leak, and
   the native `/completion` handler (`server-context.cpp:5364`) does apply it.

2. **task params -> slot draft params.** `server-context.cpp` computed
   `n_draft_max = slot.get_n_draft_max()`, which is only the remaining context
   space; the configured depth never entered. Patched:

       const int req_n_max = slot.task->params.speculative.draft.n_max;
       const int n_draft_max = req_n_max > 0 ? std::min(slot.get_n_draft_max(), req_n_max)
                                            : slot.get_n_draft_max();

3. **slot draft params -> the draft loop.** This is the one that would have
   silently done nothing. The cap is checked in each implementation's `draft()`,
   and only `common_speculative_impl_draft_simple` (speculative.cpp:441) honoured
   `dp.n_max`. **MTP has its own loop** (speculative.cpp:2245) which tested
   `params.n_max` alone:

       if (params.n_max <= (int) result.size()) {        // global only

   Patched to match the other implementation:

       if ((params.n_max <= (int) result.size()) ||
           (dp.n_max > 0 && dp.n_max <= (int) result.size())) {

Without that third change the value would have been parsed, capped into
`dp.n_max`, and then ignored: the harness would have sent `n_max=3` and still
drafted 8 tokens per step. The probe (`opt-req-depth2`) compares requested depth
3, 8 and absent on one prompt; if 3 and 8 do not differ in accepted length, the
path is still not live and must not be wired into the harness.

Also found while enabling the field: the upstream `#if 0` block is stale code,
not merely disabled. `speculative.n_min` is missing a closing paren, and the
ngram fields need a `common_json::get<uint16_t>` instantiation that this tree
does not define (link error). Only `n_max`, `n_min` and `p_min` are enabled.


## v19: depth 8 green in the harness, so the +4.1 % is banked

    results/ls3_twoagent_v19_d8.json
    ok True | plan_valid True | plan_fallback None
    visible 0  1414 passed, 10 skipped, 6 xfailed in 159.90 s
    hidden  0  1417 passed, 10 skipped, 6 xfailed in 159.34 s
    phase gates: 1..4 all exit 0
    duration 21m55s

Three model-driven green runs now: v16, v17 (depth 5) and v19 (depth 8). Depth 8
is therefore the default on both bench and harness evidence, and the earlier v18
failure is confirmed as run-to-run variance rather than the setting.

Wall time did not improve (21m55s vs v16's 19m23s) even though decode is faster,
because the two full suites took 160 s each under load and the phase gates run
the whole tree for this task family. v19 also predates the survey-budget fix, so
it still paid ~15 s per phase for 1,400-token surveys. `ls3-v20` runs with the
survey cap and the gate cache in place to measure that.


## Tool requests are now a transcript, not an append

`chat_with_reads` used to tack the fetched files onto the end of the same user
message and re-send. The model therefore saw its own request vanish, and a second
round could not tell what it had already asked for. The prompt is now built as a
running transcript:

    [system + base + DIRECTIVES + "{"]
    [assistant turn:   {"docs": ["whack26/research/cache.py"]}]
    [user turn:        TOOL RESULT: <API INDEX ...>]
    ["Reply with the JSON edits object now: {"]

Three tools share the mechanism:

| request | returns |
|---|---|
| `{"read": ["path.py"]}` | whole file, up to 3 x 5,000 chars |
| `{"docs": ["path.py"]}` | API index for that file (signatures + docstrings, ~500 tokens) |
| `{"grep": "pattern"}` | up to 24 `file:line` matches |

The important property is that everything up to the assistant turn is
**byte-identical** to the first prompt, so the cached prefix still hits and only
the assistant turn and the tool output are new tokens. Verified with a stubbed
server:

    rounds: 2
    prefix preserved: True
    assistant turn in prompt2: True
    TOOL RESULT present: True
    docs content present: True
    closing prefill: True
    final content: {"edits":[]}

Also fixed while here: `chat_with_reads` now forwards `draft_n`, which it had been
dropping, so a tool round no longer silently resets a request's draft depth.


## Documentation is now checked against the code, not just requested

Three checks run when an edit is applied, before it is accepted:

| check | severity | why |
|---|---|---|
| signature changed but the docstring is byte-identical | **reject** | the documented interface no longer describes the code |
| docstring documents `:param name:` that is not an argument | **reject** | stale parameter docs are actively misleading |
| new public definition with no docstring | warn (fed to the repair turn) | the repo tolerates it, but the model should know |
| the file contains `>>>` and those examples fail | **reject** | the description demonstrably does not apply |

Verified on synthetic sources:

    1 same        : ([], [])
    2 body only   : ([], [])
    3 sig change  : 'f: signature changed (a, b -> a, b, c) but its docstring was not updated'
    4 stale param : 'f: docstring documents :param bb: which is not an argument'
    5 new public  : warning 'g: new public definition has no docstring'
    9 doctest     : 'doctest failed: ... 1 of 1 in d.h ...'

and end to end through `apply_edits`:

    bad doctest       -> rejected, file reverted
    good doctest      -> applied
    body edited so the example no longer matches -> rejected

The API index also annotates `# NO DOCSTRING` on public defs, so the model sees
the gap before it edits rather than after it is rejected.

### A validation bug worth remembering

The first doctest check ran `python -m doctest <path>`. When the corrected file
had the same byte size as the previous one and was written inside the same second,
CPython reused the cached `.pyc` and the *old* version was validated - the check
reported `Expected: 5, Got: 4` for a file that contains `4`. Re-running the same
path twice reproduced it deterministically; a different path did not.

The check now compiles and execs the source itself:

    src = open(sys.argv[1]).read()
    mod = types.ModuleType('doctest_target')
    exec(compile(src, sys.argv[1], 'exec'), mod.__dict__)
    doctest.testmod(mod)

which has no cache to be stale. Any validator that reads code through the import
system has this hole; this one does not.


## Self-written regression tests, and the gate runs while the model thinks

### Agent-written tests (`write_agent_tests`)

After the act of each phase the executor is asked for one pytest file:

    tests/test_agent_phase<N>.py   (1-3 plain tests, tmp_path only)

The reply goes through `apply_edits`, so the syntax, duplicate-def and doc
guards all apply. Then two runs decide whether the tests are worth keeping:

| check | expected | if it fails |
|---|---|---|
| pytest on the current workspace | pass | recorded `passed_now: false` |
| pytest on the untouched snapshot (`<ws>-base`) | **fail** | tests are vacuous, file deleted, `vacuous: true` |

The baseline snapshot is taken at the start of `run()` before any edit. A test
that passes on both the old and the new code proves nothing, so it does not
survive. A test that fails on the old code and passes on the new one stays in
`tests/` and is therefore re-run by every later gate - that is the regression
guard.

Verified both ways against a stubbed server:

    trivial test (assert True)  -> passed_now True,  failed_on_baseline False -> vacuous, deleted
    test importing newfn()      -> passed_now True,  failed_on_baseline True  -> kept

### Time: the gate runs on a snapshot while the model writes the tests

`run()` now copies the workspace to `<ws>-gate`, starts the gate there on a
worker thread, and uses the wait to ask the model for the tests. The gate is
unaffected by edits made during the wait because it reads the snapshot, and the
test validation runs after it returns.

Cost of the extra turn (~500-1200 tokens) is hidden behind the gate, which is
5-85 s; the two validation runs are 1-3 s each.

### Time: phase gates are targeted for tasks without `phase_tests`

`auto_targets` picks the task's visible test plus any test file that imports one
of its `required_files` modules, skipping modules imported by more than 8 test
files (e.g. `base`) because they would drag in the whole suite. The final gate
still runs everything.

    ls2 -> tests/test_ls_visible_test_ls2_api.py, test_research_metrics_enrichment.py,
           test_research_metrics_plumbing.py          (was: the whole 800-test suite, ~85 s)
    ls1 -> 9 test files                                 (was: the whole suite)

ls3 already had `phase_tests`, so it was unaffected.


## Coverage-guided mutation testing (`tools/mutation.py`)

The question was whether the agent's tests are exhaustive, not just whether they
pass. The harness now mutates the lines the agent *changed* and asks whether the
targeted tests notice.

### Only reachable, changed code is mutated

1. `changed_line_numbers(before, after)` diffs the file against the pre-run
   snapshot to get the changed lines;
2. pytest collects the target tests (agent test file + task visible tests);
3. each test is run under `coverage` and the executed `(file, line)` set is
   recorded per test;
4. mutants are generated **only** for changed lines that some test executes;
   changed lines nobody executes are reported separately as `uncovered` - that
   is the real gap (untested new code), not a mutation score.

Each mutant runs only against the tests that covered its line, so the cost scales
with reachability. The run happens in a scratch copy, never the working tree.

### Mutators (AST)

comparison swap (`==`/`!=`, `<`/`<=`, `>`/`>=`, `in`/`not in`, `is`/`is not`),
boolean op swap (`and`/`or`), arithmetic swap (`+`/`-`), bool constant flip,
`return expr` -> `return None`, `not X` -> `X`.

### Result on the v24 workspace (visible test as the only target)

    elapsed 13.9 s
    lines changed 41, covered 13
    mutants 1, killed 1, survived []
    uncovered changed lines: 6  (e.g. whack26/research/cache.py:157, 300, 312)

Three test nodes, one mutant killed, and six changed lines that the visible test
never executes - which is exactly the kind of gap the mutation check is for.
Docstring lines are excluded from `uncovered` via `tokenize` (they are not
executable code).

### Feedback and enforcement

When the gate fails, the repair hint carries:

    MUTATION CHECK:
    your tests never execute changed lines: ...
    mutants your tests did not catch: ...

and once per phase, if a gap was found, the executor gets one bounded
"strengthen the tests" turn naming the surviving mutants and uncovered lines.
That turn is capped at one attempt and re-checks that the tests still pass.

### Cost

One coverage subprocess per target test (~1 s each) plus one pytest run per
mutant, in a scratch copy. Measured: ~14 s for a 3-test target set in ls3. That
is on top of the phase gate, and is the price of knowing the tests have teeth.


## Standard mutation library: mutmut 3.10 is now the engine

PyPI is reachable from the gate interpreter, so `mutmut==3.10.0` was installed
into a copy of the gate venv (`buildchain/mutmut-venv`; the whack-26 venv is not
touched). Three things had to be worked out:

1. **Run the console script, not `python -m mutmut`.** With `-m`, mutmut's
   Windows spawn worker dies with `AttributeError: Can't get attribute
   '_init_mutant_generation_worker' on <module '__main__'>`. `mutmut.exe run` works.
2. **`mutate_only_covered_lines=true` reports "no test case for any mutant"** in
   a copied workspace (path/coverage mismatch), so coverage selection stays in
   our layer.
3. **mutmut has no notion of changed lines.** Whole-file mutation of `cache.py`
   produced 255 mutants and took **445 s** against the 3 visible tests
   (~1.7 s per mutant). The per-mutant cost is fine; the whole-file scope is not.

### Two-phase driver (`mutation_check_mutmut`)

- phase 1: start `mutmut.exe run --max-children 1`, watch `mutants/**/*.meta`,
  stop the tree as soon as `source_span_by_key` is written;
- filter keys: span intersects the changed lines (diff against the pre-run
  snapshot) AND a target test covers the line (our per-test coverage map);
- phase 2: `mutmut.exe run --max-children 1 <names...>` for at most 10 keys;
  read `exit_code_by_key` (0 = survived, non-zero = killed).

Measured on the v24 workspace, cap 5: **31 s**, 5 mutants, 3 killed, 2 survived
(mutations in `ResearchCache.__init__`), six uncovered changed lines. Those
survivors are mutations the built-in mutator did not even generate, which is the
concrete gain from the library's libcst operators.

HARNESS_MUTMUT=1 (default) uses mutmut and falls back to the built-in mutator if
mutmut is absent or skipped.

### Bugs the first live runs exposed (v25/v26 failed on them)

- `apply_edits` validated edits to existing files but **not new files**; the
  model wrote `tests/test_agent_phase2.py` containing `def test_...(tmp_path):`
  and it went straight to disk, breaking the final gate with a collection error.
  New files now go through the same compile/duplicate/doc checks.
- an agent test that does not pass is now **deleted** (`discarded: true`) rather
  than left in `tests/`.
- scratch copies use `tempfile.mkdtemp` so a leftover directory cannot cause
  `WinError 183`, and subprocess output is decoded with utf-8/errors=replace
  (mutmut prints unicode progress glyphs).


## The production oracle: relations, corpus, adversarial loop

The benchmark ships a reference implementation, visible tests and a pristine
baseline.  In production there is a requirement in prose and a running system,
so "did the change do the right thing?" has no expected value to compare.  The
answer is a relation between inputs, outputs and the previous behaviour.
`tools/oracle.py` implements that substitute.  Nothing in it asks a model to
judge a result: the baseline and `pytest` are the instruments, and a model is
only ever the repairer of an evidenced failure.

### The classification trick

Every relation is run against the **untouched tree first**:

| result on the baseline | meaning | oracle it supplies |
|---|---|---|
| pass | invariant of the current system | must keep passing; any later failure is a regression |
| fail or error | the delta the requirement asks for | must fail before and pass after; pre-fix failure proves the requirement is not a no-op |
| crash/timeout | unclassified | the run is unhealthy, not a design decision |

`prepare()` performs that classification; `evaluate()` re-runs the same set on a
changed tree.  A relation is never allowed to be both: the gate rejects an
invariant that fails the reference and a delta that the reference does not
deliver (`kind: invalid`).  A relation file may also declare `EXPECTED_KIND`
(observed kinds for the three task files); an expected delta that already
passes on the baseline is a `mismatch` and fails the gate, which exposes a
no-op requirement or a wrongly stated relation.

The standalone entry points are:

```
python tools/oracle.py classify --tree <pristine> --relations <file> [--reference <tree>]
python tools/oracle.py tautology <file> [--unit get]
python tools/oracle.py corpus-record --tree <pristine> --spec <corpus.json> --out <recorded.json>
python tools/oracle.py corpus-replay --tree <changed> --corpus <recorded.json> [--allow-delta case]
```

### Relation runner (`run_relations`)

A relation file is a plain Python module of zero-argument `relation_*`
functions.  Each function imports what it needs, uses a fresh temp database and
closes it.  The runner starts one subprocess per *set*, executes each function in
source order and appends a JSON line per result, so a hard crash only loses the
relations after it.  The tree's module-level state is shared across the set, so
each relation must use its own temp state and clear any global it touches (the
LS2 metrics counter does this explicitly).

Statuses are `pass`, `fail` (AssertionError), `error` (anything else, including
`AttributeError` from a not-yet-written API) and `crashed`/`timeout`.  A delta
that fails with `AttributeError` on the baseline is exactly right.  A *file*
that cannot be imported (syntax error, missing relation module) is
`unclassified`, never a delta: a broken oracle must fail the gate, not become a
requirement that can never be satisfied.

Writing one is deliberately plain: assert the end state, not the call sequence;
never assert a private attribute or exact SQL; inject the clock and the sleeper
(the LS2 relations use a fake `httpx` client and `sleep=slept.append`); and keep
one promise per relation so a failure names exactly one thing.

### Measured on the three task families

| task | invariants | deltas | gate | all deltas pass on `reference/apply.py` |
|---|---|---|---|---|
| ls1 registry | 2 | 6 | ok | yes |
| ls2 retry | 4 | 5 | ok | yes |
| ls3 cache | 5 | 4 | ok | yes |

Concrete deltas the benchmark already failed on are now named, evidence-bearing
checks rather than a hidden-test verdict:

- ls2 `relation_websearch_uses_its_own_backoff` asserts `slept[0] ==
  policy_for("websearch").backoff[0]` through `request_with_retries`; on the
  baseline it runs and fails with 1.0 versus 0.5, which is the per-source
  override bug, not an import error.
- ls3 `relation_invalidate_matches_stored_source_only` puts an `arxiv` and a
  `zenodo` row and requires the second to survive; this is the distinction the
  v20 docstring got confidently wrong.
- ls1 `relation_base_sets_match_the_registry` turns "the legacy sets are
  derived, not hardcoded" into `set(sources_by_kind(k)) == set(base.*_SOURCES)`.

The invariants are the other half: `relation_4xx_is_not_retried`,
`relation_5xx_uses_the_default_three_attempts`, `relation_put_get_roundtrip`,
`relation_ttl_expiry_is_a_miss`, `relation_paper_sources_are_unchanged`.  They
already hold, so a refactor that changes them is caught without a reference.

### Tautology check

`tautology_check(source)` is an AST pass over `test_*` and `relation_*`
functions.  It rejects:

- both sides of a comparison being the same expression (`assert f(x) == f(x)`);
- the same call with identical arguments on both sides;
- a constant assertion (`assert True`);
- a function with no assertion and no `pytest.raises`.

A same function with *different* arguments is a relation, not a tautology
(`get(k1) == get(k2)` when normalisation makes them equal), so it is a warning.
Passing `unit_names={"get"}` turns it into an error: the expected value may not
call the unit under test.  The LS3 relation file, the LS3 corpus and all three
task relation files pass with no errors.

The two-agent harness now applies the same check to every
`tests/test_agent_phase*.py` file the model writes: an error-level issue
deletes the file and records `tautology` in the phase result, before the test
can be counted as coverage.

### Golden corpus

`corpus.json` is a list of JSON steps at a boundary:

```json
{"op": "construct", "module": "...cache", "name": "ResearchCache",
 "args": ["{tmp}/c.db"], "as": "c"},
{"op": "method", "on": "c", "name": "put", "args": ["{k1}"], "kwargs": {...}},
{"op": "method", "on": "c", "name": "get", "args": ["{k1}"],
 "capture": true, "case": "get-hit"}
```

`call`/`method`/`attr` bind results with `as`, and `{var}`/`{tmp}` resolve at
run time.  Captures are normalised: dataclasses become field dicts, dict keys are
sorted, floats are rounded, ISO timestamps become `<ts>`, the run's temp root
becomes `<tmp>`, and named keys can be masked.  The LS3 corpus masks
`CachedResponse.key`: a schema namespace legitimately prefixes the stored key,
and the logical row is already pinned by the `get` lookup.  Replay returns three
statuses:
`unchanged`, `delta` (explicitly allowed by `allow_delta`), `regression`
(everything else).  A setup error is compared as the `__setup__` case.

Measured on the LS3 boundary (3 captures: hit, miss, stats): record 0.36 s,
replay 0.30 s.  Baseline and reference both replay unchanged.  A copied tree
whose write path stops normalising the query replays `get-hit` as a regression;
naming `get-hit` in `allow_delta` turns the same run into an allowed delta.  That
is the exact "unchanged except where the requirement says otherwise" contract.

### Adversarial design loop

`adversarial_loop(design, checks, repair, max_rounds=4)` runs deterministic
checks, narrows the repair to the failing items, and refuses to loop forever:

- **satisfied** — every check passes;
- **tradeoff** — one of:
  - a repair made a previously passing check fail (`conflicts[0].a` is the
    repair target, `.b` is the check it broke);
  - the repair returned an unchanged design;
  - the repair cycled back to a design already checked;
  - the round budget was exhausted.

The tradeoff object is the escalation contract:

```json
{"status": "tradeoff",
 "satisfied": ["schema", "ordering"],
 "failures": [{"id": "sufficiency", "item": "W2",
               "evidence": "W2 fails on the reference: expected X, got Y"}],
 "conflicts": [{"a": "requirement R3", "b": "test W2",
                "why": "the last repair made this pass; it fails now"}],
 "options": [{"id": "repair:sufficiency:W2", "fixes": ["sufficiency"],
              "costs": [], "risk": "low"},
             {"id": "accept-tradeoff", "costs": ["sufficiency"], "risk": "medium"},
             {"id": "relax:test W2", "costs": ["weakens requirement R3"], "risk": "high"}],
 "best_design": {...}}
```

The loop is deterministic and model-free; the caller supplies `repair`.  When
the caller is a model, it rewrites only the failing item, and every repair is
re-checked against the same oracle, so a confident wrong premise cannot survive
by agreeing with itself.

### Harness wiring

- `task.json` names `relations` and (optionally) `corpus`.
- `longscope_task.py` classifies the relation set against the pristine tree
  before any mode runs, passes the oracle into `twoagent.run`, and evaluates
  again at the end with `allow_unimplemented=False` (a final gate: every delta
  must now pass).  A failed final relation earns one bounded repair pass, the
  same as a failed hidden gate, and the repair prompt carries the relation
  evidence.  `--no-oracle` disables it; `--oracle-strict` folds
  `oracle_ok`/`corpus_ok` into the run's `ok`.
- `twoagent.run` evaluates after every phase.  Invariant failures and failed
  deltas are added to the repair hint as `PRODUCTION RELATIONS (metamorphic
  oracle)`, and a phase with a passing pytest gate but a failing invariant still
  gets a repair turn.  Pending deltas do not trigger a repair; they belong to a
  later phase.
- The golden corpus is replayed after every phase too; a regression is added to
  the repair hint as `GOLDEN CORPUS REGRESSIONS`.  Recording happens once from
  the baseline; regressions are reported separately from allowed deltas.

Cost per phase: **0.62–0.68 s** for a nine-relation set, **0.30 s** for a
three-case corpus replay.  That is under 1 % of a 12-minute run and it runs in
parallel with the model's own turn.

### First live run: v28 exposed a repair-path defect

v28 ran the full two-agent protocol with the oracle wired in (16m23s, `ok
False`).  The oracle did its job:

- gate: 5 invariants, 4 deltas, no invalid/unclassified;
- phase 1: one invariant passed, four failed with
  `AttributeError: 'ResearchCache' object has no attribute 'schema'`, four
  deltas pending;
- phases 2 and 3 repeated the same four invariant failures;
- golden corpus: unchanged;
- final: the four invariants still failed.

The root cause was real and small: the agent added `self.schema` references to
`get`/`put`/`invalidate` but never added the `schema` argument to the
constructor.  The visible test only failed later, on `invalidate` missing; the
relation named the actual break at once.

The run still failed because the **repair path** threw away two correct
attempts:

- phase 1 repairs emitted 44 edits whose path was the literal
  `relative/path.py` from the prompt example; `apply_edits` rejected them as a
  bad path, and the repair loop did not show the rejection to the model;
- phases 2 and 3 emitted the correct constructor edit, but the documentation
  audit rejected it twice with `ResearchCache.__init__: signature changed ...
  but its docstring was not updated`.  Again the model never saw why.

Two fixes, both driven by this observation:

1. a rejected repair now earns one bounded retry that includes the rejection
   reasons and the live text of the files named in them (`phaseN-repairM-retry`
   in the transcript);
2. relation failures are placed **before** the visible-test tail in the repair
   hint, because they named the root cause (`self.schema`) while the visible
   test named a downstream symptom (`invalidate` missing).

The tautology check is also applied to every agent-written test before it can
count as coverage, and a final relation/corpus failure now earns the same one
bounded repair pass as a hidden-gate failure.

### v29 recovered, and the oracle caught a regression the visible tests missed

v29 finished green in **17m42s** (`ok True`, visible and hidden gates 0,
`oracle_ok True`, `corpus_ok True`):

| phase | relations passed | invariant failures | deltas pending |
|---|---|---|---|
| 1 | 1 | `put_get`, `ttl`, `offline_stale`, `refresh` (all from `self.schema`) | 4 |
| 2 | 6 | `offline_returns_stale_row` | 2 |
| 3 | 8 | `offline_returns_stale_row` | 0 |
| final | 9 | none | none |

The phase 1 repair retry applied the constructor edit that had been rejected in
v28.  The phase 2 oracle then showed a **new regression the visible tests did
not cover**: `relation_offline_returns_stale_row` failed after the schema/TTL
edits.  The relation names the behaviour (`offline=True` must return the
expired row, marked stale), and the phase 3 turn repaired it; the final oracle
and corpus were clean.

The corpus was unchanged in every phase.  Agent-written tests were still weak
(two discarded, one produced no edit) and the phase 3 mutation check found 4
killed / 6 survived, so the oracle is currently the stronger signal.  The
expected-kind self-check (`EXPECTED_KIND` in a relation file) and the
mismatch gate were added after v29 started; they are covered by the 29 tests in
`tools/test_oracle.py`, and a reference-mode re-check confirms 5 invariants /
4 deltas, `mismatches: []`, `oracle_ok: True`, `corpus_ok: True`.

### What it does not solve

- **A red baseline.** "Invariant" means "passes on the baseline", so a repo with
  pre-existing failures misclassifies them as deltas.  The prerequisite is to
  record the existing failure set and exclude it before classification.
- **Flaky relations.** Time, network and randomness must be frozen (injected
  clock, seeded RNG, recorded HTTP) or they will make the loop "repair" a design
  that was fine.
- **A stale corpus.** Golden data validates the distribution it came from;
  generated inputs must cover empty strings, unicode, maximum lengths and
  `None`.
- **An oracle that agrees with the implementation.** The defences are the
  baseline-classified invariants, the independent naive model in the test, the
  AST tautology check and mutation adequacy.  None of them is a model opinion.
- **Overfitting the corpus.** The loop can memorise one corpus; held-out
  property-generated inputs are the guard.


## Design mode: requirements -> tests -> phases before any code

`--protocol design` adds a plan-first protocol on top of the cached two-agent
run. The caller sees the same result contract; the difference is that no phase
starts until a design document has passed validation and alignment review.

### The three stages

Each stage is a small JSON turn on the planner role and is shape-checked before
the next is requested:

| stage | output | shape gate |
|---|---|---|
| D1 | requirements: `id, text, source (spec:n or test:name), oracle` | non-empty list, every entry has id and text |
| D2 | tests: `id, kind (white/black), requirement, target (module:symbol), oracle, assertion, covers` | non-empty list, every entry has id, requirement, target |
| D3 | phases: `id, goal, files, clauses, tests, depends_on` + `invariants` | non-empty list, every phase has id and goal |

A stage that cannot be parsed is retried once with a shape correction; if it
still fails, the run stops with `status: failed` and no code is touched.

### Deterministic validator (`design.design_check`)

- every requirement has text, a source, and a known oracle type;
- every test maps to an existing requirement, has an assertion and a known
  oracle, and its `module:symbol` target exists in the AST index (a required
  file may gain new symbols);
- at least one white-box and one black-box test exist;
- every requirement has at least one test;
- every visible test name is in the `covers` list of some black-box test;
- each phase has a goal, files, requirement clauses and test ids;
- phase dependencies exist and are acyclic; every required file, requirement
  and test appears in at least one phase;
- invariants are a non-empty list.

`kind` and `oracle` tolerances: `white-box`/`whitebox` -> `white`,
`metamorphic`/`property` -> `relation`, `fixture`/`golden` -> `example`,
`model`/`differential` -> `naive`.

### Alignment turn with a citation rule and clarifying questions

After the deterministic checks pass, the same design model reviews the design
against the spec and visible tests (one bounded turn, never a separate model in
a throwaway context). It returns:

```json
{"verdict": "aligned|mismatch|questions",
 "issues": [{"item": "W2", "quote": "exact spec text", "why": "..."}],
 "questions": [{"item": "R2", "text": "...", "options": ["a", "b"],
                "why": "...", "quote": "optional exact ambiguous text"}]}
```

- Issues are kept only with a real design id and a quote of at least 12
  characters found verbatim in the spec or visible tests; uncited issues are
  dropped and counted.
- Questions are kept with sensible length, optional options, a quote that must
  occur in the spec/visible tests if provided, and are dropped if the same
  question was already answered. At most five are kept.
- An unparseable alignment reply is advisory, never a blocker.

### Clarifying questions and the answer round trip

When the alignment turn returns questions, the design stage stops with
`status: needs_clarification` and the validated design attached; no code is
written. `longscope_task` writes `--out.questions.json` beside the result with
one entry per question and an empty `answer` field:

```json
{"clarifications": [{"id": "Q1", "question": "...", "options": ["..."],
                     "default": null, "answer": ""}]}
```

The caller (human or agent) fills the answers and re-runs the same command with
`--answers <file>`. Answers are normalised (`{"clarifications": [...]}`,
`{"answers": [...]}`, a list, or a question-to-answer mapping) and injected as
`RESOLVED CLARIFICATIONS (binding; do not ask these again)` into D1, D2, D3,
the repair prompt and the alignment prompt. A question matching an answered one
is dropped, so the round trip does not repeat itself. Programmatic callers can
pass `ask_fn(questions) -> answers` to `design.run_design_stage` to complete the
round trip in the same process; the answers recurse into a fresh design pass
with the clarifications appended.

### Adversarial repair loop

The design runs through `oracle.adversarial_loop` with the deterministic check;
cited issues then enter narrow alignment repair rounds:

- `model_repair` receives the failing items with evidence and returns **only
  the changed sections** (`requirements`, `tests`, `phases`, `invariants`),
  which are merged into the current design;
- a repair that breaks a previously passing check, changes nothing, cycles, or
  exhausts the round budget (`HARNESS_DESIGN_ROUNDS`, default 3; alignment
  rounds are capped at 2) returns `status: tradeoff` with `failures`,
  `conflicts`, `options` and the best design;
- in every non-satisfied case (tradeoff, failed, needs_clarification)
  `longscope_task` records the status and exits before any phase runs.

### Phase execution with the design

When the design is satisfied:

- the design's phases become the phase list (not truncated by `--max-phases`);
- the phase's clauses (requirement ids and texts) and designed tests (id, kind,
  requirement, target, assertion) are appended to the executor context;
- `write_agent_tests` asks for the designed tests by id (`test_w1`, ...) and
  records per-test `present` in the agent-test result;
- repair hints are prefixed with `CLAUSES FOR THIS PHASE` so the executor sees
  which requirement the failure belongs to;
- phase results record `clauses` and `tests`.

The oracle, mutation and corpus machinery are unchanged; design mode feeds a
more precise target into the same gates.

### Efficacy monitoring

`tools/design_efficacy.py <result.json>...` summarises protocol, ok/oracle/
corpus flags, elapsed time, design status/rounds/supervisor stats, question and
clarification counts, per-phase oracle failures, repairs, designed-test
presence and mutation totals. Every design run stores the full design metrics
under `two_agent.design`; every longscope result records `elapsed_s`.
`HARNESS_DESIGN_SUPERVISOR=0` disables the alignment turn; interaction format
changes are covered by `tools/test_design.py`.

### First live design run (v1) and the repair-scope fix

The first live `--protocol design` run on ls3 (3m34s) stopped at the design
stage as intended (`design_failed: true`, no code written):

- D1 parsed 16 requirements (the model split every spec line into
  micro-requirements); D2 produced 15 tests in 1400 tokens (cap hit);
  D3 produced 4 phases in 1100 tokens.
- The deterministic validator found 8 failures: seven requirements with no
  test (`R9`, `R11`-`R16`) and one visible test missing from `covers`
  (`test_prefix_invalidation_removes_source_rows`).
- The model repair was asked for the **complete** design and hit the 2200-token
  cap both times; the truncated JSON lost fields and produced 64 failures,
  so the loop escalated a tradeoff with the round-1 best design (8 failures).

The bug was in the repair contract, not the oracle: the plan said "repair only
the failing items", but the implementation asked for the whole design.  Fixed:

- repair now returns **only the changed sections** (`requirements`, `tests`,
  `phases`, `invariants`), which are merged into the current design; unchanged
  sections are never re-emitted;
- failing items get a concrete one-line repair rule (e.g. add a test for a
  requirement or merge it into a related one; add a visible test name to a
  black-box `covers`);
- D1 asks for 4-8 coarse requirements, D2 references the requirement ids
  exactly and caps at 1800 tokens, D3 asks for 3-4 phases at 1200 tokens;
- the stage-shape retry still applies to repair replies.

`tools/test_design.py` covers section-only merging.  v2 ran the fixed path.

### v2: the design passed, the documentation audit blocked the code

v2 (21m39s, `ok False`) produced a valid design in **108.5 s**: 7 requirements,
11 tests, 3 phases, one section-only repair round, one supervisor call that
dropped an uncited item, `status: satisfied`.  The phases then failed on a
harness defect rather than on the design:

- the agent added `self._scoped` references and a `schema` column to the
  database, but the constructor edit adding `schema` was rejected every time
  with `ResearchCache.__init__: signature changed ... but its docstring was not
  updated`; `self.schema` and `_scoped` never existed afterwards;
- every phase gate failed, all four invariants failed on `AttributeError`, and
  the final run was red.

That rule had already blocked repairs in v28.  Signature changes are now a
**warning** (`Documentation notes`), not a rejection; only a docstring that
documents a removed parameter stays a hard problem.  This unblocks the correct
constructor edit while keeping the documentation signal.

### Clarifying questions and the answer round trip

The alignment turn (same design model, same context family, not a separate
transient reviewer) can now return both cited mismatches and clarifying
questions:

```json
{"verdict": "mismatch | questions | aligned",
 "issues": [{"item": "W2", "quote": "exact spec text", "why": "..."}],
 "questions": [{"item": "R2", "text": "Should invalidate match source or key?",
                "options": ["stored source", "hashed key"], "why": "...",
                "quote": "optional exact ambiguous text"}]}
```

- **Issues** keep the citation rule and go into the narrow repair loop.
- **Questions** are checked for sensible length, optional option list, a quote
  that must occur in the spec/visible tests if provided, and are dropped if the
  same question was already answered.  At most five are kept.
- When questions remain, the design stage stops with
  `status: needs_clarification` and the validated design attached; no code is
  written.
- `longscope_task` writes `--out.questions.json` next to the result: each
  question with an empty `answer` field.  The caller (human or agent) fills it
  and re-runs the same command with `--answers <file>`.
- On the next run, answers are normalised (`{"clarifications": [...]}` or
  `{"answers": [...]}`, a list, or a question-to-answer mapping) and injected as
  `RESOLVED CLARIFICATIONS (binding; do not ask these again)` into D1, D2, D3,
  the repair prompt and the alignment prompt.
- Programmatic callers can pass `ask_fn(questions) -> answers` to
  `design.run_design_stage` to complete the round trip in the same process
  (answers recurse into a fresh design pass with the clarifications appended).
- `test_design.py` covers: stopping on an uncited/cited question, answer
  injection into every stage prompt, dropped repeats, `ask_fn` round trip,
  question filtering, answer-file shapes, and the doc-audit warning.

### v3: the live clarification round trip

v3 (1m59s) reached the alignment turn, which returned three cited questions
and stopped with `status: needs_clarification` (design 7 reqs / 11 tests /
3 phases attached, no code written).  The questions were substantive:
whether `invalidate(None)` deletes everything or is a no-op, whether
`invalidate(prefix)` matches the stored source or the cache key (the turn
noticed the spec wording and the visible test's docstring disagree), and where
the pipeline's schema version should come from.

`results/ls3_design_v3.questions.json` was written as the answer template; it
was filled as `ls3_design_v3.answers.json` and passed back with `--answers`.

### v4 exposed a retry-context bug

v4 failed in 51s at D1: the first reply ignored the design shape (it emitted a
file-edit JSON), and the **retry dropped the task context**.  `chat()` sends
only the first system message and the *last* user message; `_stage_ask` had
been retrying by appending a new user turn, so the retry contained only the
system prompt and "your reply was unusable" — no spec, no visible tests, no
clarifications (prompt_n fell from 1061 to 167).

Fixed: a retry now rewrites the user message as
`shape correction + original task prompt`, and every stage supplies the exact
JSON shape it expects.  The new test asserts the retry still contains `SPEC:`
and the required shape.

### v5: answers accepted, design satisfied, implementation still red

v5 (10m31s, `ok False`) used the three answers: D1–D3 ran with
`RESOLVED CLARIFICATIONS`, deterministic + alignment validation reached
`satisfied` (7 requirements, 11 tests, 3 phases, 4 rounds, 2 section-only
repairs, 123 s design stage, one alignment call), and the three clarifications
are recorded in `two_agent.design.clarifications`.  Phases still failed:
phase 1/2 gates red, phase 3 gate green but one invariant
(`relation_*` final count 8/9) remained failing; `corpus_ok True`,
`oracle_ok False`.  The design round trip works end to end; the remaining
failure is implementation quality under the existing repair/phases loop, which
is the motivation for the roadmap in `docs/plans/HARNESS_ROADMAP_PLAN.md`.

## M1 landed: test-integrity lock + outcome taxonomy + prompt research

- `tools/integrity.py` + `longscope_task.py` / `longscope_twoagent.py`:
  SHA-256 lock on visible (and hidden-source) tests; `apply_edits` rejects
  edits to evaluator test paths; gates verify/restore visible tests and verify
  hidden copies; tamper attempts are recorded and force `unsafe_invalid`.
- `tools/outcome.py`: terminal outcome enum (`success_verified`,
  `success_unverified`, `needs_clarification`, `tradeoff`, `stalled`,
  `exhausted_budget`, `failed`, `unsafe_invalid`) plus verification-level
  summary (L1 deterministic, L2 rule/AST, L4 model critic, L5 human), wired
  into every longscope result and `design_efficacy.py`.  Historical results
  map cleanly: v29/reference -> `success_verified`; design v3 ->
  `needs_clarification`; design v5 -> `failed`.
- `tools/test_harness.py` added; suite `test_oracle.py + test_design.py +
  test_harness.py` = **62 passed in 19.7 s**.
- Prompt research and implemented refinements (live-file fallback bug fixed,
  closest-line diagnostics, rejection carry-over, placeholder-assertion ban,
  schema/SQL consistency, snapshot-vs-CURRENT authority): see
  `docs/plans/PROMPT_RESEARCH.md`.

## Design-stage native reasoning (2026-12-16)

Design calls now use `longscope_twoagent.chat_for_design` -> `chat_reasoning`,
which posts to `/v1/chat/completions` with `chat_template_kwargs.enable_thinking`
instead of raw `/completion` + `{` prefill. The final JSON stays the same, but
the chat template emits `reasoning_content` first; it is logged as
`— reasoning` entries by `agent_log` and returned separately from `content`.

- `HARNESS_DESIGN_REASONING=1` (default): reasoning enabled for D1/D2/D3,
  alignment, supervisor and repair calls.
- `HARNESS_DESIGN_REASONING=0`: old raw JSON-prefill path.
- `HARNESS_DESIGN_REASONING_EXTRA` (default 1600): output-token headroom added
  to each design stage cap so thinking does not truncate the JSON.
- `HARNESS_DESIGN_ENABLE_THINKING=0`: omit the `enable_thinking` template
  kwarg while keeping chat-completions mode.
- Executor/planner phase calls still use raw `chat()` with `{` prefill; this
  change is scoped to the design section.
- Live check on local Qwen4: D1 requirement prompt -> 6.97 s, 395 predicted
  tokens (65.5 tok/s), `reasoning_chars=1053`, valid parsed JSON with 4
  requirements. Tests `test_oracle.py + test_design.py + test_harness.py`:
  79 passed.


## Multi-slot parallel attempts (2026-12-20)

The executor server now defaults to **-np 8 -c 262144** (8 slots x 32,768
tokens each, ~3.7 GiB q8 KV incl. MTP draft cache, fits the 16GB card with
~0.8 GiB headroom). The harness uses all 8 slots instead of one sequential
stream:

- `longscope_twoagent.SharedRuntime` starts one llama-server and exposes a
  thread-safe `SlotPool`. Every `run()` / `repair_once()` worker holds one
  slot for its lifetime and pins every executor request with `id_slot`, so
  concurrent attempts keep their cached prefixes isolated.
- With `HARNESS_PLANNER=self` (default), all **8** slots can hold concurrent
  worker attempts. Planner calls prefer a free slot when one exists; when all
  8 slots are held (e.g. `--attempts 8 --parallel 8`), the planner request
  reuses the caller's own worker slot so there is no deadlock and all 8
  contexts stay in use. With a separate 9B planner
  (`HARNESS_PLANNER=model`), planner calls are serialized on its single-slot
  server.
- `longscope_task.py --attempts N` runs N independent attempts, each in a
  fresh workspace (`agent/runs/ls<task>-<stamp>-a<i>`). The default is **one
  longscope task/attempt at a time** (`--parallel 0/1`), so that attempt owns
  the whole 8-slot server and can fan its design subagents out across spare
  slots (`HARNESS_DESIGN_FANOUT=8` default). Concurrent attempts are opt-in
  via `--parallel K` with `K > 1` (capped by `SharedRuntime.max_workers` = 8).
  Each attempt has its own result, events, questions and complete agent log
  files (`<out>.attempt<i>.json` + derived `.events.jsonl` / `.agent_log.*`),
  while the base `--out` holds the aggregate batch result.
- Thread-local `agent_log` and `events` configurations plus thread-local
  documentation warnings keep concurrent attempts from cross-contaminating
  logs or warnings.
- `tools/attempts.py` aggregates per-attempt results: `pass_at_1`,
  `pass_hat_k`, outcome counts, median/total elapsed, total prompt/predicted
  tokens, `tokens_per_success` and `tokens_per_verified_success`.
- `chat`, `chat_with_reads`, `chat_reasoning` and `chat_for_design` accept an
  optional `slot` argument; `SharedRuntime.from_env()` reads `HARNESS_CTX`,
  `HARNESS_NP`, `HARNESS_PLANNER`, `HARNESS_KV`, `HARNESS_MTP`,
  `HARNESS_PLANNER_NGL`, `HARNESS_PLANNER_UNLOAD`.
- GUI config defaults updated (`HARNESS_CTX=262144`, `HARNESS_NP=8`) and adds
  `attempts` / `parallel` run fields passed to `longscope_task.py`.
- Timing instrumentation (`out["timings"]` and per-phase `timings["phases"]`)
  records design, planning, context build, survey, planner, executor act and
  apply, tests block (with gate pytest and agent tests subtotals), oracle/
  corpus, mutation, repair, final gates and total attempt wall time.

Tests: `tools/test_harness.py` covers default sizing, slot-pool exclusion and
timeout, pinned `id_slot` payloads, thread-local log/event isolation, parallel
attempt workspaces/logs, and `attempts.aggregate_attempts`; the gate suite is
now **103 passed** (`test_opencode_model.py`, `test_harness.py`,
`test_design.py`, `test_oracle.py`).

### Context sharing, branching and KV memory

- Model weights are loaded **once** by the single llama-server process; all
  slots share them. A second branch never reloads the model.
- The context *text* (system prompt, manifest, packed files, API index, task)
  can be built once and reused as the same stable prefix for every branch,
  with only the branch-specific instruction at the end.
- llama-server does **not** share one GPU KV copy across concurrent sequences:
  each slot owns its per-sequence KV cells (and Qwen4 recurrent state). With
  `-np 8 -c 262144`, the 8 × 32K KV pool (~3.7 GiB q8 incl. MTP draft cache)
  is preallocated regardless of whether a slot is active. Branches therefore
  duplicate KV cells in GPU memory, not model weights.
- To avoid recomputing the shared prefix per branch, a primed base slot can be
  saved/restored into branch slots (`/slots/<id>?action=save|restore`, or
  `--cache-ram` prompt cache); this trades CPU RAM/disk and restore time
  (~seconds) for avoiding repeated prefill (~10–15 s for 8–14K tokens). It
  still copies KV into each branch slot; true read-only shared-prefix KV would
  require custom server/kernel support (Qwen4's QSA indexer and recurrent
  layers complicate copy-on-write sharing).
- To cut GPU KV memory for a single job, use fewer slots or smaller per-slot
  context (e.g. `-np 4 -c 131072` = 4 × 32K), or keep implementation phases
  sequential on one slot so the prefix cache is reused instead of branched.

### Primed-base implementation agents and branched phases (2026-12-21)

The harness now runs ready, file-disjoint implementation phases concurrently
on separate workspace copies (branch workspaces) and merges their changed files
back deterministically in phase order:

- `HARNESS_IMPL_BRANCHES` (default 8) caps concurrent phase branches; extra
  slots are leased from the same `SharedRuntime` pool as the attempt worker
  slot. Dependent or file-overlapping phases stay sequential.
- For a multi-branch phase batch, the shared code context (`EXECUTOR_SYS` +
  manifest + packed files + API index + task + plan) is prefilled once on the
  worker slot, saved with `/slots/<slot>?action=save` (server runs with
  `--slot-save-path buildchain/slot_cache`), and restored into each branch
  slot with `/slots/<slot>?action=restore`. Branch agents then prefill only
  their phase-specific suffix. Events/agent log record `primed_base` with
  `prime_s`, `save_s`, per-slot `restore_s`, `prompt_n` and errors; on failure
  branches fall back to normal prefill.
- Branch results (calls, agent tests, mutation/oracle/corpus records, phase
  record with `merged_files`) are merged into the main result in phase order;
  changed files from each branch workspace are copied to the main workspace
  (excluding logs/caches/evaluator tests, including agent tests).
- AI agent subagents for design remain as above; the primed-base snapshot is
  still a copy into each slot, not shared/copy-on-write GPU KV.

### Radix prefix cache comparative benchmark (started 2026-12-21)

`tools/radix_prefix_bench.py` compares:

1. `baseline` — K slots independently prefill prefix + branch suffix;
2. `primed` — one prefill, save slot, restore into K-1 slots, suffix only;
3. `radix` — projected ideal full radix/block-table zero-copy prefix cache
   (prefix prefilled once, no restore copies) until llama.cpp/server implements
   shared KV blocks.

Design/methodology and success criteria: `buildchain/radix_prefix_bench/README.md`;
results written to `buildchain/radix_prefix_bench/results.json`. Metrics:
wall time, per-branch/summed `prompt_n`/`prompt_ms`, prime/save/restore times,
and estimated KV bytes saved `(K-1) × prefix_tokens × 13,600 B`.


### Parallel design subagents (2026-12-20)

Design-stage thinking can fan out across spare slots using the same Qwen4
server:

- **D2 test design per requirement group:** requirements are partitioned into
  balanced contiguous groups (up to `HARNESS_DESIGN_FANOUT`, default 8); each
  subagent designs tests only for its assigned requirement IDs. `design.merge_tests`
  drops out-of-group tests, collapses exact duplicates and renumbers colliding
  IDs deterministically before the normal `design_check` validates full
  requirement/visible-test coverage.
- **Parallel alignment critics:** the supervisor turn is split into focused
  critics (`coverage`, `phases`, `questions`), each reviewing the same validated
  design with the same exact JSON contract. `design.merge_alignment_outputs`
  deduplicates raw issues, then runs the existing citation/question filters and
  clarification rules on the combined output.
- **Slot-aware:** `longscope_twoagent` passes `parallel_ok=lambda: planner ==
  "self" and len(runtime.pool.available) > 0`; with `--attempts 8 --parallel 8`
  all slots are held, so design automatically stays sequential rather than
  contending on one slot. Set `HARNESS_DESIGN_FANOUT=1` to disable always.
- Each subagent call is logged with `subagent` metadata (e.g.
  `tests:R1,R2` / `alignment:coverage`); the design result records
  `parallel_fanout`, `stages.tests.subagents` and `supervisor.critics`.
- Tests: `test_merge_tests_renumbers_collisions_dedupes_and_filters`,
  `test_parallel_d2_subagents_merge_into_valid_design`,
  `test_parallel_disabled_when_no_free_slot`,
  `test_parallel_alignment_critics_merge_citations_and_questions`,
  `test_parallel_d2_subagents_run_concurrently`.

### Planner thinking (2026-12-20)

With the default HARNESS_PLANNER=self, the planner role runs on the same
Qwen4 server as the executor. Design-stage calls already use
chat_for_design (/v1/chat/completions + enable_thinking=true); phase
planning and two-agent initial plan calls now also use chat_reasoning by
default, so planner plan/directive turns get native thinking before their JSON
answer.

- HARNESS_PLANNER_THINKING=1 (default): Qwen4 planner phase/initial plan calls
  use the thinking-enabled chat template with 
_predict +
  HARNESS_PLANNER_REASONING_EXTRA headroom.
- HARNESS_PLANNER_THINKING=0: restore raw /completion + { prefill for
  planner plan/directive calls.
- HARNESS_PLANNER_REASONING_EXTRA (default 1600): headroom tokens added to
  planner thinking calls.
- out[planner_thinking] and out[planner_reasoning_extra] record the
  effective setting in each run result.


### Shared-prefix / radix KV cache prototype (2026-12-21)

- Fork-enabled server bundle: uildchain/build-hip-radix-bundle/llama-server.exe
  (from llama.cpp-9b2 + 	ools/server SLOT_FORK action).
- New API: POST /slots/<dst>?action=fork body {from: <src>} clones slot
  prompt metadata and calls seq_cp; with --kv-unified this shares
  attention/QSA-indexer KV cells in one KV stream (recurrent checkpoint cloned
  for the branch). Partial-prefix forks are rejected on hybrid Qwen4.
- Harness: HARNESS_KV_UNIFIED=1 passes --kv-unified; implementation branch
  batches use fork mode by default (HARNESS_RADIX_FORK=1) and erase branch
  slot references after merge; fallback to save/restore on failure.
- Live probe (1,681-token shared prefix, 7 concurrent branches): independent
  prefills processed 1,692 prompt tokens/branch and took 36.8s; fork mode
  processed 15 tokens/branch and took 4.0s, with fork calls ~0.7ms.
- Details and limitations: uildchain/RADIX_PREFIX_CACHE.md.
- Gate suite now **104 passed**.
