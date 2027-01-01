# GUI customisation and capabilities

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** GUI preferences/controller/widget changes follow
> `AGENTS.md` / `docs/CODE_QUALITY.md`: keep widgets separate from controller/config
> logic, preserve compatibility facades/CLI/env/schema contracts, add regression
> tests for every failure, avoid new broad exception handlers, and run the CPU
> gate plus GUI suites with `buildchain\gui-venv\Scripts\python.exe`.

The Qt6 control surface is customisable through a persistent preference model,
theme system, editor options, layout controls, menu actions, a command palette
and filterable settings.

## Preferences (`Ctrl+,` or Run → Preferences…)

`tools/gui_prefs.py` defines the persisted JSON preferences (written to
`buildchain/gui_prefs.json` by the real app; tests use temporary paths). Open
the Preferences dialog from the Run toolbar, **File → Preferences…**, or the
command palette.

| Preference | Options / range | Live effect |
| --- | --- | --- |
| Theme | Dark (VS Code), Light, High contrast | Re-applies palette/stylesheet to every widget, updates syntax highlighters, line-number gutters/current-line colours, menus, docks, docs pages, agent-log detail and question cards |
| UI font size | 8–16 pt | Application font for labels, buttons, forms |
| Code font size | 8–20 pt | All `CodeEditor` widgets (planned changes, input preview, selected file, command preview, result, activity) |
| Tab size | 2, 4, 8 spaces | Tab insertion in editable code editors + tab stops |
| Show line numbers | on/off | Line-number gutter on all code editors |
| Wrap file viewer lines | on/off | Selected-file viewer wrap mode |
| Wrap model-input lines | on/off | Model input preview/result wrap mode |
| Auto-open questions side panel | on/off | Pending questions pop the right-hand dock automatically; when off use banner/tab/palette |
| Questions panel side | Right / Left / Bottom | Docking area for the questions panel |
| Remember layout | on/off | Saves/restores window size and last active tab on close/startup |

The dialog includes **Restore Defaults**, **Save & Apply** and **Cancel**.
Applying updates all widgets live and saves the JSON file.

## Themes (`tools/gui_theme.py`)

- Dark, Light, High-contrast palettes with a shared QSS template (menus,
  tabs, cards, inputs, checkboxes, docks, scrollbars, status bar).
- `apply_theme(app, theme, ui_font_size)` is re-entrant and switches live.
- `docs_builder.render_qt_module_html / render_qt_symbol_html` accept
  `theme=` and use matching light/dark/high-contrast palettes and token
  colours; `_show_agent_log_entry` and question cards also re-render on theme
  change.

## Flags tab search and modified-only view

- Search box filters all 47 flag rows by **label, env-var key or tooltip**
  (multi-word match), hiding non-matching rows and empty groups.
- **Modified only** checkbox shows only values that differ from defaults.
- Modified labels are highlighted with the theme warning colour.
- Live count: `X / 47 flags shown · N modified`.
- Reset defaults clears modifications and updates the filter/count.

## Command palette (`Ctrl+K`, Run → Quick actions)

`tools/command_palette.py` provides a non-modal type-to-filter palette with
keyboard navigation (↑/↓, Enter runs, Esc closes). Commands include:

- Go to every tab (`Ctrl+1` … `Ctrl+8`)
- Open Preferences, switch Dark/Light/High-contrast theme, increase/decrease
  code font
- Launch run, Stop/Cancel, copy command/full input
- Show Questions Panel, Open Alignment Feed
- Insert planned outline, Preview plan in input, Save planned changes
- Refresh input preview, refresh docs, open docs website / API reference
- Copy/export agent log
- Reset defaults, load/save preset

## Menu bar & shortcuts

- **File**: Preferences (Ctrl+,), Command Palette (Ctrl+K), Load/Save preset,
  Reset defaults, Exit (Ctrl+Q)
- **Run**: Launch (F5), Stop/Cancel (Shift+F5), Copy command, Copy full input
- **View**: Show Questions Panel, Open Alignment Feed, theme actions,
  Increase/Decrease Code Font (Ctrl+= / Ctrl+-)
- **Go**: Go to each tab (Ctrl+1 … Ctrl+8)
- **Tools**: refresh input/docs, open docs site/API, copy/export agent log,
  insert outline, preview plan
- **Help**: About

## Layout / questions panel

- Window size and last active tab persist when *Remember layout* is on.
- Pending questions open in the right-hand side dock on the current page; the
  dock is movable, floatable, closable and can be docked left/right/bottom.
- Unknown/malformed settings in `gui_prefs.json` are sanitised to safe
  defaults.

## Tests

- `tools/test_gui_flows.py` (35 flow tests total) includes:
  - `test_gui_prefs_model_sanitize_and_persistence`
  - `test_customisation_preferences_themes_editors_dialog_and_layout`
  - `test_preferences_open_dialog_apply_and_menu_shortcuts`
  - `test_command_palette_search_keyboard_navigation_and_actions`
  - `test_flags_search_modified_only_and_reset_flow`
  - `test_theme_switching_rerenders_docs_log_and_question_cards`
- Full GUI suite: `66 passed` (`tools/test_gui.py` + `tools/test_gui_flows.py`).
- Harness/gate suite: `77 passed`.
- Light-theme, Preferences-dialog and updated Run/Docs/Flags screenshots:
  `buildchain/gui_shots_v4/`.
