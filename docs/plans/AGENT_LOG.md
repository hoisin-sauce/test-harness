# Complete agent log: thoughts, actions and live status

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** agent-log/GUI integration is maintained harness
> code. Follow `AGENTS.md` / `docs/CODE_QUALITY.md`: preserve schema/CLI/env/
> compatibility contracts, add regression tests for failures, keep core code
> generic and free of task specifics, no new broad exception handlers (ratchet),
> and keep `tools/run_cpu_checks.py`, purity, ratchet, task lint, and relevant
> GUI suites green (GUI tests use `buildchain\gui-venv\Scripts\python.exe`);
> use `gpuq` for live model runs.

The harness now records a complete per-run transcript of every model turn and
every action taken around it, plus the GUI surfaces live progress and the full
log while a run is active.

## Files written beside `--out`

For `--out results/foo.json`:

| File | Contents |
| --- | --- |
| `results/foo.agent_log.jsonl` | One complete JSON entry per event: `{seq, ts, role, kind, title, phase, text, data}`. Full texts are never truncated. |
| `results/foo.agent_log.md` | Human-readable Markdown transcript with the same entries (full text in code blocks, metadata as JSON). |

`tools/agent_log.py` owns configuration (`configure(out_path)`), writing
(`log_model`, `log_action`, `log_system`, `log_error`) and rendering
(`read_entries`, `render_text`, `render_markdown`). `longscope_task.py`
configures both files at startup and logs run start/finish and final gates.

## What is recorded

- **Thoughts** (`role=planner/executor/supervisor`, `kind=thought`): every model
  call's full output, plus any `reasoning_content`/`reasoning` field returned by
  the server (separate `— reasoning` and `— output` entries), model
  stage/attempt, timings, prompt size and parsed-shape status.
  - Design stages: D1 requirements, D2 tests, D3 phases, design supervisor /
    alignment turn, section-only design repair, shape-check retries.
  - Phase execution: initial phase plan, executor survey, planner directives,
    executor edit turns (including every read/grep/docs tool round), no-edit
    retries, rejected-edit retries, agent test generation, mutation-test
    strengthening turns, per-phase repair attempts and final hidden-gate repair.
- **Actions** (`kind=action`): tool requests (`read`, `docs`, `grep`), full tool
  results, applied edits, rejected edits with reasons, edit-batch summaries,
  documentation warnings, agent-test outcomes (written/passed/discarded/
  vacuous), visible phase gates, production oracle verdicts, golden-corpus
  replays, mutation checks, phase repair attempts/gates, live-answer waits and
  received answers, design alignment verdicts, and final gates before/after
  repair.
- **System / errors**: human planned changes, task specification, run
  configuration, design finish summary with validation history, run finish
  outcome/verification summary, and corpus/validation exceptions.

## Viewing in the UI

The **Agent Log** tab (between Changes and Documentation):

- top line shows entry counts (`N entries · X thoughts · Y actions · latest:
  [role/kind] title`);
- search box filters across titles, full thought/action text, roles, kinds,
  phases and metadata; separate **Role** and **Kind** filters; **Follow latest**
  auto-selects/scrolls live entries (turns off automatically when you select an
  older entry so new entries do not yank you away);
- left list: time, role, kind, phase, title with colored kind icons;
- right detail: full output (`FULL OUTPUT`) and structured metadata
  (`METADATA`), never truncated;
- **Refresh**, **Copy full log** (plain text, all entries), **Export
  Markdown…** (`agent_log.write_markdown`);
- live tailing on the 600 ms poll while a run is active (also handles file
  truncation/replacement and malformed lines).

## Live status strips

A **LIVE STATUS** strip appears on the Run and Changes tabs (and the Agent Log
header shows the latest entry). It is updated from harness events to show what
is happening right now:

- run starting with task/mode/protocol/planner and elapsed seconds;
- design stages (requirements/tests/phases), supervisor verdicts, clarification
  counts;
- waiting for live answers / answers received / timeout;
- phase start/goal, survey unknowns, planner directives, edits applied/rejected,
  agent test outcome, visible gate exit, oracle pass/fail, repair attempt,
  design finish, phase finish and final run outcome.

## Tests

- `tools/test_harness.py` covers `agent_log` JSONL/Markdown completeness, long
  unfenced/fenced text, env fallbacks, `_post` reasoning capture,
  `chat_with_reads` tool request/result/thought logging, and `apply_edits`
  applied/rejected logging.
- `tools/test_design.py` verifies every design model turn is logged, retry
  rejection actions are recorded, and live-answer wait/receive actions appear.
- `tools/test_gui_flows.py` covers the Agent Log tab (full detail/metadata,
  filters, follow-latest behavior, live tail append, malformed/truncated files,
  copy/export, output switch reset, end-to-end fake-runner log) and every live
  status event mapping.
