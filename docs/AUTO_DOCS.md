# Automatic codebase documentation

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** `tools/docs_builder.py` and GUI documentation
> integration are maintained harness code. Follow `AGENTS.md` /
> `docs/CODE_QUALITY.md`: preserve compatibility/CLI/env/schema contracts, keep core
> code/prompts/docs examples generic, add regression tests for every change,
> don't add broad exception handlers (ratchet), and keep
> `tools/run_cpu_checks.py`, purity, ratchet, task lint, and relevant GUI suites
> green (GUI tests use `buildchain\gui-venv\Scripts\python.exe`).

`tools/docs_builder.py` turns the Python package in a repository into
user-accessible documentation using only the standard library AST (no model or
network calls). It combines real source docstrings with clearly-labelled
auto-generated summaries inferred from signatures, dataclass fields, base
classes, decorators and method names.

## Generated artifacts

Default output directory: `buildchain/codebase_docs/` (from the pristine
`whack-26/whack26` package):

| File | Purpose |
| --- | --- |
| `index.html` | Self-contained searchable documentation website (sidebar module tree, symbol search, module/symbol pages, syntax-highlighted source with line numbers). Opens directly from `file://`, no server or CDN. |
| `API_REFERENCE.md` | Complete Markdown API reference with summary stats, table of contents, module docs, class fields/methods, function signatures, docs and auto-generated notes. |
| `docs_index.json` | Structured index (`meta`, `stats`, `modules`, `search_index`) used by the Qt Documentation tab and tooling. Includes raw source for offline viewing. |

Current generated stats for `whack26`:

- **112** modules · **218** classes · **1,494** functions/methods
- **579** source docstrings preserved verbatim
- **1,245** auto-generated descriptions (labelled `AUTO-GENERATED` / `[AUTO-GENERATED]`)
- **49,140** documented lines

`index.html` was verified with headless Edge (screenshot:
`buildchain/codebase_docs/site_preview.png`) and its inline JavaScript passes
`node --check`.

## Access in the Qt GUI

Open the **Documentation** tab:

- Documentation is loaded automatically at GUI launch and generated/refreshed
  automatically when the tab is opened if the index is missing or older than
  the package sources (the *Auto-generate / refresh on open* checkbox is on by
  default).
- Left: searchable tree of package folders → modules → classes/methods/functions
  (private helpers hidden), with colored file/symbol badges.
- Right: selected module or symbol page with summary, source/auto badge,
  docstring, inferred notes, dataclass fields, parameter/return tables, method
  lists and syntax-highlighted source excerpts with line numbers.
- **Refresh docs** re-scans and rewrites all artifacts.
- **Open docs website** opens `index.html` in the default browser;
  **Open API reference** opens `API_REFERENCE.md`.
- **Open source in Input & Context →** jumps from a doc page to the same file
  in the syntax-highlighted file viewer.

## CLI

```powershell
cd Z:\ivy-harness\research\bench\whack-arch
Z:\ivy-harness\research\.venv314\Scripts\python.exe tools\docs_builder.py
# options:
#   --repo PATH      repository root (default ..\whack-26)
#   --package NAME   package directory (default whack26)
#   --out DIR        output directory (default buildchain\codebase_docs)
#   --title TEXT     site title
#   --no-source      omit raw source from docs_index.json
```

## How it expands the earlier docs retrieval feature

Earlier the harness executor could request
`{"docs": ["whack26/research/cache.py"]}` and receive a compact API index of
signatures + docstrings on demand. The same extraction idea is now expanded
into a persistent documentation pipeline:

1. Every module in the codebase is scanned automatically (not only when the
   model asks for one file).
2. Public symbols without docstrings receive useful inferred descriptions so
   the docs are complete, while clearly marked as auto-generated; original
   docstrings are never overwritten.
3. The result is available to the user in three forms: the in-app Documentation
   tab, a searchable standalone HTML site, and a Markdown API reference plus
   machine-readable JSON.
4. Regeneration is automatic when sources change (`docs_need_refresh`
   compares package mtimes against `docs_index.json`), and explicit via the
   Refresh button or CLI.

## Tests

- `tools/test_harness.py::test_docs_builder_generates_auto_docs_index_markdown_and_site`
  covers AST extraction, inferred class/dataclass/function docs, source
  docstrings, artifacts, syntax-highlighted HTML, search index, staleness and
  CLI.
- `tools/test_gui.py::test_docs_tab_auto_generates_and_browses` covers
  automatic generation on first tab open, tree population, module/symbol
  rendering, filtering, source jump and external artifact buttons.
