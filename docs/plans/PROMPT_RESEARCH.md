# Prompt and model-improvement research (while tests run)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


Date: 2026-12-15.  Context: M1 safety work under test; prompt/model ideas gathered
from literature and from this session's transcripts (v2, v5, v28, v29).

## Literature findings and what they imply here

1. **Concrete external feedback beats self-critique.**
   Self-Refine helps code style, but without external signal self-correction
   can degrade reasoning (Huang et al., "Large Language Models Cannot
   Self-Correct Reasoning Yet"; Self-Debug shows execution/test evidence is
   the anchor).  -> Keep the oracle/tests as the only judge; repair prompts
   must quote the failing assertion/traceback/evidence verbatim and never ask
   the model to "review itself".
2. **Lost in the middle / U-shaped attention.**
   Liu et al. (2023) and subsequent practitioner guidance consistently find
   instructions and facts in the first and last ~20 % of a long context are
   used more reliably than the middle.  Our cached prefix puts the full source
   (and an old snapshot) first, then a 10-40K-token prompt, then the live file
   excerpt at the end.  -> Critical rules belong at the start of the system
   prompt and again in the final instruction; live file text must be labelled
   as superseding the snapshot, right before the edit request.
3. **Tool/ACI design matters more than prompt-only tuning.**
   The internal CodeGen report (arXiv 2604.09805) found string-replacement
   tools and edit feedback improved reliability more than prompt tuning;
   SWE-agent (arXiv 2405.15793) shows the model needs to see post-edit state
   and guards against bad edits at the tool boundary.  A simple coding-agent
   prompting guide adds "search before assuming, read before editing" and
   enough context in `old_string` to avoid multiple matches.  -> The
   strongest fixes are tool-level: live-text blocks on rejection, closest-line
   diagnosis when `find` misses, post-edit excerpts, and bounded transcript
   stuttering.  Prompt rules reinforce them.
4. **Output format constraints belong at the end, and schema quality matters.**
   Prompts should keep living rules at the start/end (stable cached prefix) and
   put the exact JSON shape in the final line; constrained decoding
   (GBNF/JSON schema in llama-server `/completion`) is a model-level lever when
   JSON parse/truncation retries dominate.
5. **Structured spec/stop conditions.**
   The "spec, not chat request" pattern (goal, scope, context, acceptance,
   stop condition) maps directly onto our design mode D1-D3 and repair loop;
   keep requirements coarse and testable.

## Evidence from our own runs that justifies specific changes

- **v5**: 19 of 20 rejected edits were `find occurs 0x`.  The repair/retry
  prompt was intended to show current file text, but the call passed `why`
  (e.g. `"whack26/research/cache.py: find occurs 0x"`) to `current_files`,
  which requires a `path.py:line` match: it returned empty text.  The model
  kept copying anchors from the stale snapshot.
- **v5**: all three agent-written tests were discarded with
  `tautological test: assertion is a constant (True)`; the test-writing prompt
  did not forbid placeholder assertions.
- **v5 phase 1**: `sqlite3.OperationalError: table api_cache has no column named
  schema` - the `CREATE TABLE`/SQL schema and constructor edit were not kept
  consistent; schema/SQL consistency was not in the executor rules.
- **v28 / design v2**: placeholder `relative/path.py` from the prompt example
  was copied literally into edits; doc audit rejected constructor signature
  edits until downgraded to warnings.
- **v5 alignment**: the alignment turn asked three questions that were already
  answered in `RESOLVED CLARIFICATIONS` (they were dropped by the filter); the
  prompt now says not to re-ask even reworded.

## Prompt/context changes implemented (2026-12-15)

- `tools/longscope_twoagent.py`
  - `EXECUTOR_SYS`: explicit snapshot-vs-CURRENT authority rule, placeholder
    path warning (`relative/path.py` is not a real path), schema/SQL/docstring
    consistency bullet, real-path examples in the tool syntax.
  - Act-rejection retry and repair-rejection retry prompts now call
    `current_files(...) or hint_files(...)` (fixing the empty live-text block)
    and state that the snapshot is stale and `find` must be copied from the
    CURRENT block.
  - `apply_edits`: when `find occurs 0x`, the rejection now includes the
    closest current line (`difflib.get_close_matches`) in `why`.
  - Phase repair loop carries the previous rejected-edit reasons into the next
    repair hint (`PREVIOUS REPAIR EDITS WERE REJECTED`), bounded to 6 items.
  - `write_agent_tests` prompt: every test must assert a concrete observed
    value, no `assert True`/placeholder constants, and when designed tests are
    supplied use their assertion text directly.
- `tools/design.py`
  - Alignment supervisor prompt: never re-ask resolved clarifications even
    reworded, and never contradict a resolved answer.

## Model-level opportunities to test next (ranked)

1. **Per-request JSON draft depth.** JSON turns accept only 0.23-0.31 tokens
   at depth 8 (code/decode 0.87-0.98). `speculative.n_max` is already supported
   per request; run design/anchor with `HARNESS_JSON_DRAFT_N=3` and compare
   wall time and output validity (no quality change expected from shorter
   verification of rejected draft tokens).
2. **Grammar-constrained JSON** for act/plan/design stages: pass a GBNF grammar
   or JSON-schema `response_format` to llama-server so a malformed edit/plan
   cannot be emitted; measure invalid-output retries and tokens.
3. **Best-of-2 with the existing deterministic validators** for slow JSON
   stages: sample at temperature 0.2-0.3, validate, keep the first candidate
   satisfying the schema; only if invalid replies are a measurable fraction.
   Best-of-N works only when the verifier is reliable and the scorer is the
   bottleneck; here the deterministic validator/oracle is a good verifier for
   schema/design items, so a hybrid (repair a few rounds, then resample from a
   clean workspace) is more promising than more self-critique rounds for
   implementation phases that stall in a bad idea.
4. **Post-edit excerpt feedback** (WP7): return the changed lines around the
   edit in the tool result instead of requiring a re-read; collapse older
   `read`/`grep`/`docs` observations to one-line stubs.
5. **Diff/progress state in prompt**: show a compact list of edits already
   applied this phase (file + line range) at the end of the prompt so the
   model knows why the snapshot is stale without re-reading whole files.

Non-goals confirmed by measurement: no extra co-resident model (VRAM/decode
cost), no expert pruning/caching based on sparsity: the MoE measurement shows
8/256 routed experts active per token but 98 % of expert-layers are reached by
just three representative harness requests (see `docs/plans/MOE_EXPERT_USAGE.md`).
