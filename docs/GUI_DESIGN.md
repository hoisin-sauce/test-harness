# Minimal Qt6 harness GUI

> **Start here:** `docs/ONBOARDING.md`, `AGENTS.md`, and `docs/CODE_QUALITY.md` are the
> canonical onboarding/rules; use `docs/TASK_RUN_CLI.md` for task runs/restores. This
> GUI subsystem note covers `harness/gui/` (`config.py`, `controller.py`,
> `widgets.py`; `tools/harness_gui.py` and `tools/gui_config.py` are
> compatibility facades). Keep headless controller/config logic separate from Qt
> widgets, preserve compatibility/CLI/env/schema contracts, add regression tests
> for every failure, don't add broad exception handlers (ratchet), and run the
> CPU suite plus GUI suites via `buildchain\gui-venv\Scripts\python.exe`
> (`docs/GUI_TEST_SUITE.md`). Keep core/controller code free of task
> specifics; use `gpuq` for live model runs.

A single-window PySide6 (Qt6) control surface for the long-scope harness,
styled like a modern dark code editor: full control of every flag, visibility
of the model input with syntax highlighting and line numbers, a human planned
changes editor, live alignment questions, live change/diff inspection, and an
auto-generated codebase documentation browser.

## Run it

```
buildchain\gui-venv\Scripts\python.exe tools\harness_gui.py
```

`buildchain/gui-venv` is an isolated venv with `PySide6-Essentials 6.12.1`
and `pytest` (created only for the GUI; the gate and whack-26 venvs are
untouched).

Optional flags: `--config preset.json`, `--screenshot DIR` (renders every tab
to PNG; use `QT_QPA_PLATFORM=offscreen` for headless, `windows` for real fonts),
`--demo-workspace DIR --demo-out RESULT.json` (preload a workspace/result at
startup; the result's sidecar `.events.jsonl` / `.questions.json` files next to
it are also loaded).

## Modern editor look & feel

- `tools/gui_theme.py` applies a VS Code-inspired dark Fusion palette and
  stylesheet: `#1e1e1e` editor / `#252526` panels / `#3c3c3c` inputs,
  `#007acc` accent, rounded group cards, compact form fields, flat scrollbars,
  styled splitters, primary/danger buttons and a blue status bar.
- `tools/gui_editor.py` provides `CodeEditor` (a `QPlainTextEdit` subclass)
  used for the planned-changes editor, command preview, model input preview,
  selected file viewer, run result and activity log:
  - painted line-number gutter (auto-sizes for digit count, current line
    highlighted),
  - Consolas monospace font, 4-space Tab insertion, current-line highlight,
  - status strip with `Ln X, Col Y · N lines · Language` for the file viewer
    and planned editor.
- File-type icons in the Input tree/docs tree (language-colored letter
  badges: Python, JSON, Markdown, CSV, TOML, HTML, SQL, shell, etc.).
- Unified diff viewer uses dark green/red diff backgrounds and cyan hunk
  headers instead of light backgrounds.
- Alignment question cards have bordered panel styling with full-width option
  buttons.

## Tabs

Eight tabs, 68 config controls, no other windows required. Run and Changes both
carry a **LIVE STATUS** strip updated from harness events (current design stage,
phase/goal, directives, edits, gate/oracle/repair results, waiting-for-answers
state, run outcome, elapsed seconds while running).

### 1. Run — task and launch
- Task (`ls1`/`ls2`/`ls3`), mode (`agent`/`reference`/`red`), planner
  (`model`/`scripted`), protocol (`design`/`two-agent`/`single`), output JSON,
  scripted plan file, max phases, oracle on/off, oracle strict, answers file,
  extra-context files, gpuq routing/name/timeout/VRAM, runner python, gpuq path.
- **Command & environment preview**: line-numbered editor showing the exact
  `set HARNESS_*=...` lines and launch command, updated on every control
  change, with Copy.
- **Launch run / Stop / Cancel**:
  - default routes through the shared scheduler (`gpuq submit ... --env K=V
    -- <python> longscope_task.py ...`), parses the returned job id and polls
    `http://127.0.0.1:8765/api/jobs/<id>`; Stop calls `gpuq cancel <id>`;
  - unticking "Route via GPU queue" launches the runner directly as a child
    process (stdout to `buildchain/gui_runs/*.log`) and Stop kills that process
    tree only;
  - presets: Reset defaults / Load preset / Save preset (JSON of all 68
    controls, including the planned-changes text).

### 2. Flags — every flag with tooltips
47 environment flags grouped into:
- **Executor Server & Model** (29), **Planner Server** (9),
  **Harness & Verification** (5), **Sampling & Decoding** (4). Each row has a
  tooltip and matching `HARNESS_*` environment override. Live-alignment
  controls generate `HARNESS_ALIGN_WAIT_FILE` / `HARNESS_ALIGN_WAIT_SEC`;
  event/question paths are derived from `--out` (`DERIVED_ENV_KEYS`).

### 3. Planned Changes — express the change in your own words
- Line-numbered Markdown editor (`planned_changes`), saved file path
  (`planned_changes_file`, default `results/planned_changes.md`), **Save now**
  (also automatic on Launch), **Insert outline**, live character count and
  `Ln/Col/lines/Markdown` status.
- **Preview in input →** jumps directly to Input & Context, selects the
  matching Design/Executor preview, refreshes immediately and opens the
  highlighted Model input tab.
- Saved text is passed as `--planned-changes <file>` and injected as a binding
  `USER PLANNED CHANGES` block into D1–D3, alignment/repair prompts and
  two-agent plan/planner/executor prompts.

### 4. Input & Context — folder tree, accurate syntax highlighting, full visibility
- Left: collapsible `QTreeWidget` directory tree with folder icons and
  colored file-type badges:
  - `whack26/` mirrors the repository hierarchy; folders collapse/expand and
    their checkboxes show Checked / PartiallyChecked / Unchecked based on
    optional descendants. Checking a folder checks/unchecks all optional
    descendants; required files and visible tests stay checked (locked).
  - `tests/` lists the task's visible tests (always included).
  - `task/` lists read-only task information (`task.json`, generated `spec.md`,
    `relations.py`, `corpus.json`).
  - Filter box hides non-matching files while keeping ancestor folders visible.
  - "Include all" / "Clear extra" toggle all optional repo files; checking a
    file updates the `Extra context files` field and `--extra-context`.
- Right: preview selector (`Executor phase prompt`, `Design D1 prompt`,
  `Raw input files`) assembled with the same prompt strings and packing rules
  as the harness (`RESOLVED CLARIFICATIONS`, `USER PLANNED CHANGES`):
  - **Model input (highlighted)** tab: line-numbered editor with full prompt,
    syntax highlighted only inside exact file blocks computed by
    `build_input_preview()` (each packed file's line range, embedded visible
    tests in the D1 prompt, API-index signatures). Prose is never falsely
    coloured as Python; Markdown headings/lists/code fences in prose are
    highlighted.
  - **Selected file** tab: header with path/chars/lines/extension, line-numbered
    syntax-highlighted source, and `Ln/Col/lines/Language` status strip.
    Highlighters: Python via `tokenize` (f-/triple-quoted strings, decorators,
    def/class names, builtins, self/cls, numbers, comments; regex fallback for
    truncated code), JSON, Markdown incl. fenced code, TOML/INI, YAML, CSV,
    HTML/XML, SQL, PowerShell/cmd/sh.
  - stats: files, chars, ≈ tokens (chars/4), context window, usage bar against
    `-c` (`HARNESS_CTX`), warnings for missing files, per-file 24k cap, pack-cap
    omission and context overflow.
  - Refresh, Copy full input, Save preview.

### 5. Alignment Questions — live unanswered questions while the model runs
- Harness side (`tools/events.py`, `design.py`, `longscope_twoagent.py`) emits
  timestamped JSONL events and `<out>.questions.json`; live wait polls an
  answers file (`HARNESS_ALIGN_WAIT_FILE` / `_SEC`) and resumes design with
  supplied clarifications.
- GUI tails events/questions: pending cards with question, Why, full-width
  option buttons and answer fields; **Save answers** writes the live answers
  file while running with live wait enabled; live event feed on the right.
- **Popup side panel on every page (same-page questions):** unanswered
  questions open automatically in a dockable right-hand **Alignment Questions
  (N)** side panel without switching tabs — the current page stays visible.
  The panel contains the compact question cards/options/answer fields,
  **Save answers**, wait-for-answers controls and **Live feed →**; it can be
  closed, moved, floated or reopened from the amber banner
  (**Focus Questions Panel →**) on Run/Changes, the tab itself, or the
  **Show questions panel** button on the Alignment Feed tab. When all
  questions are answered/cleared the side panel hides automatically.
- The Alignment Questions tab is now the full-width **Alignment Feed** (design
  stages, questions, survey unknowns, answers); clicking it while questions
  are pending also reopens the side panel. Tab title and dock title both show
  `Alignment Questions (N)`.

### 6. Changes — see what the run is doing live
- Changed files list (`A/M/D`, `+added -removed`) relative to pristine repo and
  task visible tests; colour-coded dark-theme unified diff; Run result summary
  and Activity log in line-numbered editors; "Fill answers…" dialog; auto
  refresh 600 ms; Set workspace / Load result JSON / Refresh now.

### 7. Agent Log — complete thoughts and actions transcript
- The harness writes a complete per-run log beside `--out`:
  `<out>.agent_log.jsonl` (full structured entries) and `<out>.agent_log.md`
  (human-readable transcript). Nothing is truncated.
- **Thoughts**: every model turn's full output (plus separate reasoning entries
  when the server returns `reasoning_content`/`reasoning`), with role, stage,
  attempt, timings, prompt size and shape-check status — D1/D2/D3, alignment
  supervisor, design repair, phase plans, surveys, executor turns, tool rounds,
  test/mutation/repair turns and hidden-gate repair.
- **Actions**: read/docs/grep tool requests and full results, applied/rejected
  edits with reasons, edit-batch summaries, documentation warnings, agent-test
  outcomes, gates, oracle verdicts, corpus replay, mutation checks, repair
  attempts and live-answer waits/answers.
- Agent Log tab: live tail on the 600 ms poll; search + Role + Kind filters;
  **Follow latest** auto-select behavior (switches off when you select an older
  entry); left timeline list (time, role, kind, phase, title, colored kind
  icons); right detail pane showing **FULL OUTPUT** and **METADATA**; Refresh,
  Copy full log, Export Markdown. Handles malformed lines, file
  truncation/replacement and output changes. Details: `docs/plans/AGENT_LOG.md`.

### 8. Documentation — auto-generated codebase reference
- `tools/docs_builder.py` scans the package with `ast` and writes
  `buildchain/codebase_docs/{index.html,API_REFERENCE.md,docs_index.json}`:
  - preserves source docstrings and synthesises clearly labelled
    `AUTO-GENERATED` descriptions from signatures, dataclass fields, bases and
    method names;
  - standalone searchable HTML site with sidebar tree, module cards, symbol
    search, syntax-highlighted source with line numbers; opens from `file://`;
  - Markdown API reference + structured JSON index.
- Documentation tab auto-loads at launch and auto-generates/refreshes on open
  when missing or stale. Left: searchable tree of folders/modules/classes/
  methods/functions. Right: module or symbol reference with badges, fields,
  parameters, returns and highlighted source excerpts. Buttons: **Refresh
  docs**, **Open docs website**, **Open API reference**, **Open source in
  Input & Context →**.
- Full details: `docs/AUTO_DOCS.md`; generated preview:
  `buildchain/codebase_docs/site_preview.png`.

## Evidence

Modern UI screenshots (`buildchain/gui_shots_v2/`):
`1_run.png`, `2_planned.png`, `3_input_file.png`, `4_input_model.png`,
`5_docs_module.png`, `6_docs_symbol.png`, `7_changes.png`, `8_alignment.png`.
Latest Agent Log + live-status + same-page question side-panel screenshots:
`buildchain/gui_shots_v3/1_run.png`, `2_agent_log.png`,
`3_side_panel_changes.png`, `4_side_panel_run.png`.
Customisation screenshots (Light theme, Preferences dialog, filterable Flags):
`buildchain/gui_shots_v4/1_light_run.png`, `2_light_docs.png`,
`3_light_flags.png`, `4_preferences_dialog.png`.
Earlier workflow screenshots remain in `gui_shots/` and `gui_shots_live/`;
the narrated video guide is `buildchain/video_guide/longscope_harness_guide.mp4`.

Generated documentation: `buildchain/codebase_docs/index.html` (16.6 MB
self-contained; JavaScript validated with `node --check`; rendered in headless
Edge to `site_preview.png`), `API_REFERENCE.md` (937 KB),
`docs_index.json` (4.2 MB).

Tests:
```
buildchain\gui-venv\Scripts\python.exe -m pytest -q tools\test_gui.py tools\test_gui_flows.py
# 66 passed   (31 widget/unit tests + 35 user-flow/sequence tests)

whack-26\.venv\Scripts\python.exe -m pytest -q tools\test_oracle.py tools\test_design.py tools\test_harness.py
# 77 passed
```

New tests cover the dark theme/CodeEditor line numbers/cursor status/file
icons, automatic docs generation on first Documentation tab open, docs tree
population, module/symbol rendering, search filtering, source-file jump and
external artifact buttons, plus the docs builder AST extraction, inferred
class/dataclass/function docs, source docstrings, HTML/Markdown/JSON outputs,
search index, staleness detection and CLI.

`tools/test_gui_flows.py` adds 35 exhaustive user-sequence tests (all-tab
mouse navigation, every control, presets/browse, plan editing/preview,
tree/context interactions, direct/gpuq launch/stop/error monitoring, alignment
cards/options/live answers/event feed, timeout-edit stress, changes/diff/result/
activity, Agent Log transcript/filter/tail/export, live-status strips for every
event, docs browsing/filter/refresh/error, standalone editor behaviour, rapid
tab/resize/multi-window stress, an end-to-end fake-runner live run and
`--screenshot` CLI startup). Full matrix and the UI bugs found/fixed are in
`docs/GUI_TEST_SUITE.md`. Harness tests also cover complete agent-log
capture through design/two-agent actions (`docs/plans/AGENT_LOG.md`).

## Customisation & capabilities

- Preferences dialog (`Ctrl+,` / Run toolbar / File menu) persisted to
  `buildchain/gui_prefs.json`: Dark / Light / High-contrast themes, UI and code
  font sizes, line numbers, wrap options, tab size, auto-open questions panel,
  panel docking side, remember window size/last tab. Changes apply live to
  highlighters, code editors, docs pages, agent-log detail and question cards.
- Flags tab has search across labels/env keys/tooltips, a **Modified only**
  filter, highlighted modified labels and a live `X / 47 flags shown · N
  modified` counter.
- Command palette (`Ctrl+K` / Quick actions button) filters and runs navigation,
  appearance, launch, alignment, docs, log, preset and editor commands with
  keyboard navigation; menu bar exposes File/Run/View/Go/Tools/Help with
  shortcuts (F5, Shift+F5, Ctrl+1..8, Ctrl+=/Ctrl+-, Ctrl+Q, ...).
- Full details: `docs/CUSTOMISATION.md`.

## Scope and limits

Minimal by design: no embedded model chat, no flowchart — it is a control and
observation surface over the existing runner. Changes are shown by polling the
workspace (0.6 s) and parsing logs/results; very fast intermediate edits within
one poll may be coalesced. Flags are passed to the next Launch. Model output
text is not streamed token by token; authoritative artifacts are shown.
Documentation is static analysis + heuristics (no LLM calls); auto-generated
descriptions are labelled and source docstrings are never modified.
