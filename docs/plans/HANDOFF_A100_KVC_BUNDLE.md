# A100 KVC handoff – companion bundle checklist

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md`
> and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for
> task/kernel/restore runs. This page is a subsystem/research handoff, not the
> canonical onboarding or operating rules.

Send these alongside `docs/plans/HANDOFF_A100_KVC.md`. Paths are relative to
`Z:\ivy-harness\research\bench\whack-arch` unless noted.

## 1. Source to port (required)

- `buildchain/llama.cpp-kvc/` — the whole working tree, **including uncommitted
  modifications and untracked files**. Do not ship only `kvc_attn_server.cuh`.
  - Includes `.git` (base commit `9b2d8001`) so the agent can commit/branch;
    ~198 MB total. Commit the working tree or archive the directory so untracked
    files are not lost:
    - `ggml/src/ggml-cuda/kvc_attn_server.cuh` (new)
    - untracked `ggml/src/ggml-cuda/template-instances/fattn-tile-instance-*.cu`
      files (generated FA instances)
    - all modified files listed in the handoff (server-context, kv-cache,
      qwen4exp, fattn, common, etc.)
  - `.bak`/`.bak2` files are scratch and can be omitted.
- `buildchain/build_kvc_opt.bat` — reference only, shows the HIP build config
  (FA quants list, generator, server flags); do not run on A100.
- `buildchain/llama.cpp-9b2/` — optional; only needed if the agent wants to diff
  KVC-tree changes against the 9b2 base. The off arm for A/B is the same CUDA
  binary with `GGML_KVC_ATTN=0`, so a separate base build is not required.

## 2. Documentation / reference evidence (recommended)

- `docs/plans/HANDOFF_A100_KVC.md` (the handoff itself)
- `docs/plans/HANDOFF_A100_KVC_BUNDLE.md` (this checklist)
- `docs/plans/KVC_UNIFIED_BEST.md`
- `docs/plans/KVC_SERVER_INTEGRATION.md`
- `docs/plans/KVC_KERNEL_VERSION_LEDGER.md`
- `docs/plans/KVC_RADIX_ADAPTATION.md`
- `docs/plans/HARNESS_KVC_VALIDATION.md`
- Reference HIP results to compare format/expected outputs against:
  - `buildchain/kvc_attn_server_check.json` / `.log`
  - `buildchain/kvc_best_probe.json` / `.log`
  - `buildchain/kvc_best_bt_check.json` / `.log`
  - `buildchain/kvc_best_bt_check_q88_bt.json`
  - `buildchain/kvc_reuse_probe2b.json` / `.log`
  - `buildchain/kvc_state_compare4.json` / `.log`
  - `buildchain/kvc_radix_server_probe.json` / `.log`
  - `buildchain/kvc_q51_prompt_compare.json` / `.log`

## 3. Model weights (required)

Both Qwen4-35B-A3B UD-IQ2_XXS shards (~21.8 GB total):

- `models/qwen4-35b-a3b-iq2xxs/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` (~11.06 GB) — main model
- `models/qwen4-35b-a3b-iq2xxs/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf` (~10.73 GB) — PLE shard, passed with `--ple`

The agent can override their location with `HARNESS_MODEL` / `HARNESS_PLE`.
Budget disk for the model (~22 GB) plus CUDA build (~several GB) plus
logs/state files. Check free GPU VRAM before the `-c 131072` test: IQ2_XXS is
~22 GB on disk, so 40 GB A100 is tight at large ctx (start at `-c 32768`);
80 GB is comfortable.

## 4. Validation probes and their Python dependencies (required for the gates)

Probe scripts (stdlib-only; no GPU Python packages needed):

- `tools/_kvc_attn_server_check.py`
- `tools/_kvc_best_probe.py`
- `tools/_kvc_best_bt_check.py`
- `tools/_kvc_radix_server_probe.py`
- `tools/_kvc_reuse_probe2b.py`
- `tools/_kvc_state_compare4.py`
- `tools/_kvc_q51_prompt_compare.py`
- `tools/_kvc_prev_kernel_check.py` (optional old-kernel A/B)

They import `tools/longscope_twoagent.py` for model/PLE/env helpers and
`tools/_kvc_radix_server_probe.py`; `longscope_twoagent.py` in turn imports
the `harness/` package and a few small `tools/` modules. Bundle:

- `tools/*.py` (all Python files; ~8 MB) — **exclude** the huge binary dirs
  `tools/llama-b13077-rocm/` (~2 GB) and `tools/llama.cpp/` (~180 MB)
- `tools/contract_repair/`
- `harness/` (~6 MB)
- Python 3.10+ (the reference venv is 3.14; probes only use the standard
  library, verified import works without extra packages)
- Alternatively, the agent can make the few `_kvc_*.py` scripts fully
  env-driven / standalone; if so, keep the same probe logic and output schema.

Probe scripts currently hardcode:
- exe path `buildchain/build-hip-kvc-opt/bin/llama-server.exe`
- device args `-dev ROCm0 -mg 0`
- Windows `.exe`, `cwd=EXE.parent`, and `longscope_twoagent` paths

Set `KVC_PROBE_EXE` / `KVC_ATTN_EXE` / `KVC_BEST_EXE` to the CUDA binary, change
the device to `CUDA0` (or omit `-dev`), and adapt paths for Linux. Keep HIP
scripts runnable if editing in place; prefer env overrides or copies.

## 5. Target A100 host environment (required)

- NVIDIA A100 GPU with exclusive/idle access (`nvidia-smi` confirms model and
  free memory)
- NVIDIA driver + CUDA toolkit with `nvcc` supporting `sm_80` (CUDA 11.8+ or
  12.x; `-DCMAKE_CUDA_ARCHITECTURES=80` or `80-real`)
- CMake >= 3.18, Ninja (or Make), C++17 host compiler (GCC/Clang; MSVC if
  Windows), `git` optional
- CMake flags: `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80
  -DGGML_CUDA_FA=ON
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;q8_0-q5_1;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3"
  -DLLAMA_BUILD_SERVER=ON -DGGML_BUILD_TESTS=OFF -DLLAMA_CURL=OFF`
- Write access to create `buildchain/build-cuda-kvc/` and write probe
  JSON/log outputs under `buildchain/`
- GPU serialization: use the host's scheduler (`gpuq` if present) or run one
  server/probe at a time; do not overlap GPU runs. A single model load plus
  KV cache at `-c 131072` can approach 40 GB-class A100 limits — monitor VRAM.
- Required server runtime config for probes: `-fa on -ctk q8_0 -ctv q5_1
  -ub 256 -b 8192 --cache-ram 0 --kv-unified -ngl 99 --fit off --jinja
  --no-webui`, `--ple <shard2>`; env `GGML_KVC_ATTN=1` for on arm / `0` off,
  optional `LLAMA_RADIX_TAIL_CKPT`, `LLAMA_KV_BLOCK_TABLE=1` for radix arms.

## 6. What is NOT needed

- `buildchain/build-hip-kvc-opt/` and any HIP/ROCm binaries
- ROCm/TheRock venv, Windows `.bat`/vcvars toolchain, `rocm-venv/`
- `tools/llama-b13077-rocm/` (2 GB prebuilt ROCm reference) and `tools/llama.cpp/`
- Other model directories / STQ / DFlash packs / other buildchain probe outputs
- A separate stock/baseline build (off arm = same CUDA binary with
  `GGML_KVC_ATTN=0`; use `GGML_KVC_ATTN` gates for A/B)

## 7. Expected outputs back from the agent

- CUDA patch/diff or commit of `llama.cpp-kvc` (must keep HIP path intact)
- `buildchain/build-cuda-kvc/` build (or equivalent) and build log
- `kvc_attn_server_check.{json,log}` (off vs on parity + gate/dispatch lines)
- `kvc_best_probe.{json,log}` (MTP off/on, radix tail on/off, optional block table)
- `kvc_best_bt_check*.{json,log}` (block-table radix arms)
- `kvc_reuse_probe2b` / `kvc_state_compare4` outputs (aligned reuse byte identity)
- Short A100 report: off vs on decode tok/s per workload (repeats + spread),
  output checks, any regressions/tuning findings, recommended A100 defaults.
