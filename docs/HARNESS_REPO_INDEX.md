# Harness repo skeleton / symbol index

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** `tools/repo_index.py` and its harness integration
> are part of the purity-checked core import graph. Follow `AGENTS.md` /
> `docs/CODE_QUALITY.md`: keep core code/prompts/comments/defaults generic, preserve
> compatibility facades/contracts, add regression tests for every failure, don't
> add broad exception handlers (ratchet), and keep
> `tools/run_cpu_checks.py`, purity, ratchet, and task lint green. Task data
> belongs under `buildchain/longscope/<task>/`; use `gpuq` for live model runs.

Status: implemented and unit-tested (CPU only; no GPU/model benchmark run).

## Files

- `tools/repo_index.py` — new deterministic, stdlib-only Python AST extractor
  and query helper module. No LLM/network/embeddings/GPU calls.
  - `generate_index(ws, out_dir=None) -> dict` writes `repo_skeleton.md` and
    `symbol_index.json` when `out_dir` is given and returns fingerprint, stats,
    modules, tests, `skeleton_md` and `symbol_index`.
  - CLI: `python tools/repo_index.py --ws <dir> --out-dir <dir>` (also
    `--find-symbol`, `--read-range path:start-end`, `--grep`, `--fingerprint`,
    `--no-tests`, `--skip-dir`).
  - Per module: purpose/module docstring, public exports (`__all__` or public
    top-level names), public class/function/method signatures, first-line
    contract, source path + 1-based inclusive line range (decorators included),
    duplicate definition flags (undecorated defs; property setters / overloads
    exempt), env-var (`FOO_BAR`) and CLI-flag (`--flag`) references found in
    docstrings/string literals, and related test files (cheap module-stem match).
    Tests under top-level `tests/` are indexed separately under `tests`.
  - Noisy dirs are skipped (`__pycache__`, `.git`, `.venv`, `.pytest_cache`,
    hidden dirs, `node_modules`, build/dist, etc.); tests are configurable
    (`include_tests` / `--no-tests`).
  - Stable ordering and `sort_keys=True` JSON; no timestamps or absolute paths
    in the artifacts.
  - Query helpers: `load_index`, `find_symbol`, `read_range`, `format_range`,
    `grep_matches`, `grep_repo` (bounded hits/line length, skips noisy dirs),
    `workspace_hash`, `workspace_fingerprint`.
- `tools/longscope_twoagent.py` — env-gated integration:
  - `skeleton_enabled()`, `repo_index_safe()`, `skeleton_selected_files()`,
    `build_skeleton_common()`, `build_common_context()`.
  - `chat_with_reads()` now accepts `find_symbol` (string or list) and
    `read_range` (single `[path, start, end]` or list of lists/dicts) alongside
    `read`, `docs`, `grep`; results are authoritative live workspace text with
    path/line headers, and tool requests/results are logged.
  - `repair_once()` also uses the skeleton base + tool loop when the env gate is
    on; default path unchanged.
- `docs/tools/REPO_INDEX_SKILL.md` — local skill/instruction file for agents/models.
- `tools/test_repo_index.py` — new tests (determinism, line ranges, duplicate
  detection, symbol lookup, range reads, grep limits, fingerprint, env gate and
  context selection, `chat_with_reads` tool loop with mocked `_post`).
- No C++/server files, GPU server flags, or probe scripts were touched.

## Env flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `HARNESS_SKELETON` | `0` (off) | `1`/`force` always uses skeleton + symbol index + selected full source; `auto`/`2` builds both skeleton and legacy bases and returns the shorter one. Unset/0 preserves existing behavioryte-for-byte. |
| `HARNESS_SKELETON_MAX_CHARS` | `48000` | Deterministic cap for the skeleton block in the cached context; task-selected/required modules are ordered first before truncation with a note. |
| `HARNESS_SKELETON_SOURCE_CAP` | `90000` | Cap for packed full source of selected files (still overridden by `HARNESS_PACK_CAP` if that env var is set, via `pack()`). |

No server command-line flags or model/server lifecycle behavior changed.

## Cached context and retrieval contract

With `HARNESS_SKELETON=1`, the cached common base contains:

1. `repo_skeleton.md` / compact symbol index (signatures, docstring contracts,
   line ranges, duplicate flags, env/flag refs, related tests) — **not source**.
   Selected full-source files are excluded from the skeleton to avoid duplication.
2. Full source only for selected files: current phase file(s) (or the union of
   the current parallel phase batch) + `extra_context` + `visible_test_paths`.
   Non-phase `task.required_files` are skeleton-only and fetched on demand; all
   other modules are skeleton-only. `auto` returns the legacy pack instead when
   the skeleton context would be larger.
3. Explicit tool instructions: fetch exact live source before editing; treat
   retrieved `CURRENT <path> lines a-b (authoritative; use this text for find)`
   blocks as authoritative; never copy edit anchors from the skeleton.

`chat_with_reads()` tool keys:

- `{"find_symbol": "name"}` or `{"find_symbol": ["a", "b"]}` — live index
  lookup, up to 3 queries × 3 matches; each match returns signature/contract
  plus bounded live source (≤1200 chars each, ≤9000 chars total).
- `{"read_range": [["path.py", 10, 40]]}` or list of
  `{"path": ..., "start": ..., "end": ...}` dicts — up to 3 ranges, exact
  1-based inclusive live lines (≤120 lines/4000 chars each, ≤9000 total), with
  `CURRENT` path/line headers.
- Existing `read` (≤3 `.py` files), `docs` (≤3), `grep` (≤24 hits) unchanged.
- Existing `rounds` limit (default 2) still bounds tool turnaround; requests
  and results are written to the agent log with the new keys in `data`.

## Measured savings (CPU-only local measurements)

Measured on `Z:\ivy-harness\research\bench\whack-26` (118 modules, 139 tests,
3,874 indexed symbols):

- Full indexed `.py` source: 3,377,545 bytes.
- `repo_skeleton.md`: 154,525 chars (~4.6% of full source, ~21.8× smaller).
- `symbol_index.json`: 2,270,128 chars (machine index on disk; not placed in
  context in full).
- `generate_index` median wall time: 1.99 s over 3 runs (pure CPU stdlib).
- Bounded skeleton common base (`HARNESS_SKELETON_MAX_CHARS=48000`) vs legacy
  pack-only common base for current tasks:
  - `ls1`: 100,950 chars (skeleton mode) vs 59,729 chars (legacy, 6 required
    files).
  - `ls2`: 80,603 vs 37,594 chars.
  - `ls3`: 77,504 vs 33,240 chars.

Auto-selection benchmark (`tools/_harness_skeleton_ab.py`,
`buildchain/harness_skeleton_ab.json` / `harness_skeleton_ab_gpu.json`):

- ls1 (phase file + visible tests; 6 legacy required files): legacy 61,628 chars
  vs forced skeleton 51,130 chars; **auto picked skeleton** (17% smaller).
- ls2: legacy 38,618 vs forced skeleton 50,211; **auto picked legacy** (no
  regression over legacy).
- ls3: legacy 36,080 vs forced skeleton 60,407; **auto picked legacy** (no
  regression over legacy).
- Synthetic wide task (30 required modules, one phase file): legacy 21,443
  chars vs skeleton 12,411 chars (**42% smaller**); auto picked skeleton.
- CPU build cost: legacy ~18-109 ms; skeleton index generation + context
  ~2.0-2.8 s on the 118-module fixture (no persistent index cache yet).
- GPU prefill A/B on Qwen4 (block table off, MTP off, synthetic wide task):
  legacy `prompt_n=6810`, `wall=16.043s` (`prompt_ms=16026`);
  skeleton `prompt_n=4408`, `wall=9.671s` (`prompt_ms=9646`) →
  **35% fewer prompt tokens, 1.66× faster prefill**. No model-quality/Gate
  A/B run was performed; retrieval correctness is covered by unit tests only.

## Remaining limitations

- Python sources only; non-Python files are ignored (except `read_range` and
  grep helpers can read/search `.py` files only in the harness tool caps).
- Env/flag extraction is a cheap string-literal regex heuristic (uppercase
  underscore strings may include false positives; flags require `--name`).
- Definitions only: no call graph / references (use `grep`).
- Duplicate detection exempts decorated functions (property setters,
  `@overload`) to avoid false positives.
- `related_tests` is a module-stem substring match, not an import-graph match.
- The index is regenerated per common-base build and once per
  `chat_with_reads` tool loop when `find_symbol` is requested (~2 s on the
  full fixture); no persistent cache yet.
- Selected full source is still a phase-start snapshot; live text comes from
  `read` / `read_range` / `find_symbol` (and existing `current_files` /
  `hint_files` retry hints).
- Unit tests mocked all model calls; the GPU A/B above measured prefill only,
  not task success/quality. Auto mode currently pays the ~2 s index build even
  when it falls back to legacy; a persistent/fingerprint cache is the next
  optimization.
