# Exhaustive GUI user-flow test suite

> **Start here:** `docs/ONBOARDING.md`, `AGENTS.md`, and `docs/CODE_QUALITY.md` are the
> canonical onboarding/rules; use `docs/TASK_RUN_CLI.md` for task runs/restores. GUI
> changes must keep widgets separated from controller/config logic, add
> regression tests for failures, preserve compatibility contracts, and avoid
> new broad exception handlers. Run the mandatory CPU gate
> (`tools/run_cpu_checks.py`) plus the GUI suites with
> `buildchain\gui-venv\Scripts\python.exe` as documented below and in
> `docs/CODE_QUALITY.md` §3.2. See `docs/GUI_DESIGN.md` for GUI layout.

## Files

- `tools/test_gui.py` — 31 unit/widget tests (config schema, highlighters,
  tree logic, previews, result parsing, individual dialogs/editor behaviour,
  sample screenshot rendering).
- `tools/test_gui_flows.py` — 35 user-sequence/workflow tests that drive the
  full `MainWindow` with real Qt events (`QTest.mouseClick`, `keyClicks`,
  keyboard editing, timers, child processes, dialogs) under an offscreen Qt
  platform. An autouse hook captures any unhandled Python exception raised in
  a Qt slot and fails the test.

## How to run

```powershell
cd Z:\ivy-harness\research\bench\whack-arch
buildchain\gui-venv\Scripts\python.exe -m pytest -q tools\test_gui.py tools\test_gui_flows.py
# 66 passed
```

Harness/gate regression suite after the GUI fixes:

```powershell
..\whack-26\.venv\Scripts\python.exe -m pytest -q tools\test_oracle.py tools\test_design.py tools\test_harness.py
# 77 passed in 21.94s
```

## Covered user journeys (`test_gui_flows.py`)

| Test | User flow / coverage |
| --- | --- |
| `test_user_journey_switch_every_tab_and_back` | Real mouse clicks across all 7 tabs, status-bar tab label, Documentation load |
| `test_every_flag_widget_updates_config_and_preview` | Every one of the 68 controls: bools, spinners, choices, text; config + command preview; reset defaults restores all |
| `test_run_tab_presets_save_load_reset_and_invalid` | Save/Load/Reset presets, planned text round-trip, invalid preset warning, cancel |
| `test_fields_browse_buttons_open_save_and_multi` | File browse open/save/multi actions, plan load, outside-repo path fallback, cancel |
| `test_planned_changes_type_outline_save_and_preview_flow` | Typing in Markdown editor, highlight, Insert outline, Save now, Preview-in-input jump for design vs two-agent, save-error warning |
| `test_tree_mouse_selection_folders_filter_and_task_switches` | Mouse select tree file, task.json/spec.md viewer, folder collapse/expand, filter, Include all/Clear extra, switch every task |
| `test_input_preview_views_copy_save_and_extra_context` | Preview selector design/executor/files, Refresh, Copy full input, Save preview, extra context, missing-file + pack-cap warnings, Copy command |
| `test_direct_launch_finishes_saves_plan_and_cleans_live_answers` | Launch direct subprocess, auto-save plan, delete stale live answers, tick to completion, result/activity |
| `test_direct_launch_stop_kills_own_process` | Launch long child process, Stop/Cancel kills own process tree |
| `test_gpuq_launch_error_monitoring_cancel_flow` | gpuq submit error, running→failed status polling, cancel call |
| `test_alignment_question_cards_actions_and_live_answers_flow` | Empty state, pending cards/options, option click, typed answer, Save answers (normal vs live file), running waiting status, answered clear |
| `test_alignment_live_wait_timeout_editing_stress` | Regression coverage for the reported timeout-edit crash: mouse arrow click, keyboard edit, cycling 0/1/3600/etc while questions are pending, debounce preview refresh, live-wait toggle env vars |
| `test_alignment_events_feed_all_types_incremental_and_malformed` | Every event type JSONL rendered, malformed lines ignored, incremental tail read, truncated/replaced file offset reset |
| `test_alignment_banner_click_and_auto_switch_from_run` | Auto-switch from Run, banner action jump, no repeat switch after user leaves, spin edit with pending cards |
| `test_changes_review_flow_diff_results_activity_and_answers` | Load result JSON, changed list, select each diff, dark diff HTML, result summary, Activity, Fill answers stub, Set workspace, Refresh now, Auto-refresh timer |
| `test_changes_live_update_deleted_added_files_and_gate_log` | A/M/D statuses, diff for each, live source edit, gate-log tail activity |
| `test_changes_answers_dialog_and_cancel_error_paths` | AnswersDialog save/cancel, invalid result JSON handling, cancel workspace chooser |
| `test_find_workspace_picks_latest_real_run_dir` | Workspace discovery ignores gate/base dirs and respects launch time |
| `test_docs_full_browser_filter_refresh_source_and_open_actions` | Docs tree, typed search filter, method page, Open source jump, Refresh docs, open website/API reference, missing source status |
| `test_docs_generation_failure_is_reported_without_crashing` | Failed doc repo error message, restore + regenerate |
| `test_cancel_paths_for_file_dialogs_and_answers_dialog` | Cancel all file/folder dialogs leaves clean state |
| `test_standalone_code_editor_behaviour` | Line-number gutter toggle, Tab inserts 4 spaces, read-only ignores typing |
| `test_rapid_tab_switching_resize_timeout_and_multi_window_stress` | 6 rounds of all-tab churn, 4 window sizes, timeout cycling, 3 windows docs open/close, close with pending timers |
| `test_repeated_refresh_alignment_and_errors_do_not_leave_bad_state` | Pending→answered cycles, broken questions JSON, missing output directory |
| `test_flags_tab_scroll_and_tooltips` | Flags scroll area, every field tooltip, scrolled flag changes still update preview |
| `test_end_to_end_live_run_questions_answers_and_completion` | Fake runner process emits events/questions, GUI tick auto-switches, user clicks option + Save answers, runner consumes live answers and writes result; GUI shows answered state + `success_verified` + feed/activity |
| `test_cli_screenshot_mode_renders_all_seven_tabs` | Real `harness_gui.py --screenshot` CLI process start-up and 8-tab PNG output |
| `test_agent_log_tab_full_thoughts_actions_filters_copy_export_and_tail` | Agent Log tab: full thought/action detail + metadata, role/kind/text filters, follow-latest vs older selection, live append, malformed/truncated files, copy, Markdown export, output switch reset |
| `test_live_status_strips_update_for_every_event_type` | Run/Changes LIVE STATUS mapping for every harness event type, shared label text and running elapsed suffix |
| `test_gui_prefs_model_sanitize_and_persistence` | Preference defaults, coercion/clamping, JSON save/load, corrupt-file fallback |
| `test_customisation_preferences_themes_editors_dialog_and_layout` | Live theme/font/line-number/wrap/tab preferences, highlighter+editor+docs/log re-render, auto-open off + dock area, PreferencesDialog values/restore, remember window size + last tab across restart |
| `test_preferences_open_dialog_apply_and_menu_shortcuts` | Preferences dialog accept path saves JSON, menu bar actions/shortcuts, tab navigation, code font actions, theme menu |
| `test_command_palette_search_keyboard_navigation_and_actions` | Command palette typed filter, Enter/Esc, arrow navigation, Go-to-tab and theme commands |
| `test_flags_search_modified_only_and_reset_flow` | Flags search across key/label/tooltip, hidden groups, modified highlight/count, modified-only filter, reset clears |
| `test_theme_switching_rerenders_docs_log_and_question_cards` | Light/contrast/dark switching re-renders docs HTML, Agent Log detail and question cards |

## Bugs found and fixed while building this suite

1. **`--screenshot` crashed on the 7th tab** — the filename list had only six
   entries after the Documentation tab was added (`IndexError` on tab 7).
   Added `"documentation"` (`7_documentation.png`).
2. **Launching jumped to the wrong tab** — `start_run` (and demo launch) used
   `tabs.count() - 1`, which became Documentation instead of Changes after the
   new tab was appended. Both now explicitly land on the Changes tab (index 5).
3. **Missing tooltips on two custom-built controls** — the Planned Changes
   editor (`planned_changes`) and live-wait timeout spin box
   (`live_wait_timeout`) did not expose their metadata tooltips. Both now set
   the tooltip from `gc.FIELDS_BY_KEY`.
4. **Alignment timeout editing** — the reported crash could not be reproduced
   after fixes, so a dedicated stress flow now exercises mouse-arrow clicks,
   keyboard edits, value cycling, pending cards, debounce refreshes and
   live-wait toggling under the slot-exception hook.
