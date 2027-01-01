# Repo skeleton / symbol index skill

> **Start here:** `docs/ONBOARDING.md` is the new-agent quickstart, with
> `AGENTS.md` / `docs/CODE_QUALITY.md` as canonical rules and `docs/TASK_RUN_CLI.md` for
> task runs/restores. This is a historical design plan; current implementation
> lives under repository-root `harness/design/` with legacy facades in
> `tools/design*.py`. The harness integration and `tools/repo_index.py` must
> stay generic (no task ids/domain symbols), preserve compatibility contracts,
> add regression tests, avoid new broad exception handlers, and keep
> CPU/purity/ratchet/task-lint gates green; use `gpuq` for live runs. Keep this
> skill's examples generic; task data stays under
> `buildchain/longscope/<task>/`.

A compact deterministic skeleton + symbol index replaces the full-repository
source pack in the cached shared prefix. It is generated locally with Python's
`ast` module only (no LLM, no network, no embeddings, no GPU).

## When it is active

- Harness: `HARNESS_SKELETON=1` (default off) makes the executor's cached
  common base contain:
  1. `repo_skeleton.md` (signatures, docstring contracts, line ranges,
     duplicate-definition flags, env/flag references, related tests), and
  2. exact full source **only** for selected files (current phase files,
     `task.required_files`, `extra_context`, visible tests).
- Everything else in the repository is represented by the skeleton only and
  must be fetched on demand.
- Budget knobs: `HARNESS_SKELETON_MAX_CHARS` (default 48000),
  `HARNESS_SKELETON_SOURCE_CAP` (default 90000).

## Retrieval contract (model / agent instructions)

1. The global context has the **skeleton** — signatures and contracts only.
   It is a snapshot from the start of the phase and is **not source**.
2. Before editing any file or symbol, fetch exact live source with a JSON tool
   request (inside the reply object, then the harness sends the result back):
   - `{"find_symbol": "ResearchCache"}` or
     `{"find_symbol": ["cache_key", "ResearchCache.get"]}` — returns matching
     symbol metadata plus live source blocks for the matches.
   - `{"read": ["whack26/research/cache.py"]}` — full live file.
   - `{"read_range": [["whack26/research/cache.py", 80, 130]]}` or
     `{"read_range": [{"path": "whack26/research/cache.py", "start": 80, "end": 130}]}`
     — exact 1-based inclusive line range.
   - `{"grep": "pattern"}` — bounded repo search (`path:line: text`).
   - `{"docs": ["whack26/research/cache.py"]}` — signature/docstring index.
3. **Treat retrieved source as authoritative.** Every returned block is headed
   `===== CURRENT <path> lines <start>-<end> (authoritative; use this text for find) =====`
   and comes from the live workspace.
4. **Never copy exact edit anchors from the skeleton.** Anchors (`find` text)
   must be copied verbatim from the live retrieved `CURRENT` block, never from
   the skeleton, the snapshot, or memory.
5. If a symbol is missing from the skeleton (truncated skeleton or new code),
   use `find_symbol`, `grep`, or `read_range` rather than guessing.
6. An entry marked `!! DUPLICATE xN` means several definitions share a name and
   only the last one runs: replace the old one instead of adding another.

## Local CLI

```powershell
# write repo_skeleton.md + symbol_index.json
python tools/repo_index.py --ws <workspace> --out-dir <out-dir>

# query helpers from the CLI
python tools/repo_index.py --ws <workspace> --find-symbol ResearchCache
python tools/repo_index.py --ws <workspace> --read-range whack26/research/cache.py:80-130
python tools/repo_index.py --ws <workspace> --grep "HARNESS_SKELETON"
python tools/repo_index.py --ws <workspace> --fingerprint
```

Skip `--no-tests` to omit top-level `tests/`; `--skip-dir NAME` adds extra
directories to skip (built-in skip list: `__pycache__`, `.git`, `.venv`,
`.pytest_cache`, hidden dirs, `node_modules`, build/dist, etc.).

## Python API

```python
from pathlib import Path
import repo_index as ri

res = ri.generate_index(ws, out_dir)
# res["skeleton_md"], res["symbol_index"], res["fingerprint"], res["modules"]

idx = ri.load_index(out_dir)
hits = ri.find_symbol(idx, "ResearchCache")          # list of symbol entries
r = ri.read_range(ws, "whack26/research/cache.py", 80, 130)  # 1-based inclusive
block = ri.format_range(ws, "whack26/research/cache.py", 80, 130)
print(ri.grep_repo(ws, "schema", max_hits=24))
h = ri.workspace_hash(ws)
```

Harness helpers (`tools/longscope_twoagent.py`):

- `skeleton_enabled()` — checks `HARNESS_SKELETON=1`.
- `repo_index_safe(ws)` — build the index without aborting a run on failure.
- `skeleton_selected_files(ws, task, phase=..., phases=...)` — files packed in full.
- `build_skeleton_common(...)` — the compact cached common base.
- `build_common_context(...)` — env-gated switch between legacy pack and skeleton.
- `chat_with_reads(...)` — handles `find_symbol` / `read_range` alongside
  `read` / `docs` / `grep`, logs tool requests/results, and respects the
  existing round and cap limits.
