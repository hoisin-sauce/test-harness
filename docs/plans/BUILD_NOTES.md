# Windows HIP buildchain notes (RX 9060 XT, gfx1200)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


Goal: compile llama.cpp from source on this Windows box with TheRock 10.2, with
no system ROCm, no driver change and no reboot. This is the prerequisite for
any kernel/fork experiment.

## Installed pieces

| Piece | Location | Version |
|---|---|---|
| TheRock ROCm | `buildchain/rocm-venv/Lib/site-packages/_rocm_sdk_devel` | 10.2.0a20260930 |
| clang | `<rocm>/lib/llvm/bin/clang++.exe` | AMD clang 24.0.0git, `x86_64-pc-windows-msvc` |
| HIP | `<rocm>/bin/hipcc.bat` | 7.17.26391 |
| device bitcode | `<rocm>/lib/llvm/amdgcn/bitcode` | contains `ocml.bc` |
| CMake | `buildchain/tools-venv/Scripts/cmake.exe` | 4.5.1 |
| Ninja | `buildchain/tools-venv/Scripts/ninja.exe` | 1.13.2 |
| MSVC | VS 2019 BuildTools | 19.29.30159 (v142) |
| source | `buildchain/llama.cpp-latest` | `a48159c` (2026-12-11) |

TheRock install (private venv, ~1.6 GB of wheels):

```
python -m pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
  "rocm[libraries,devel,device-gfx1200]==10.2.0a20260930"
rocm-sdk init
```

## Gotchas hit on this machine

1. **clang is not on `PATH` by default.** It lives in `<rocm>/lib/llvm/bin`,
   not `<rocm>/bin`. `<rocm>/bin` only has `hipcc*` wrappers.
2. **`clang++ -x hip` cannot find the device library.** TheRock puts bitcode at
   `<rocm>/lib/llvm/amdgcn/bitcode`, which clang's ROCm autodetection does not
   probe (it expects `<rocm>/amdgcn/bitcode`). Symptom:
   `cannot find ROCm device library; provide its path via '--rocm-path' ...`.
   Fix: `--rocm-device-lib-path=<rocm>/lib/llvm/amdgcn/bitcode`.
3. **`CMAKE_HIP_FLAGS` is ignored.** On Windows llama.cpp's
   `ggml/src/ggml-hip/CMakeLists.txt` hardcodes `CXX_IS_HIPCC TRUE`, so the
   HIP language is never enabled and `.cu` files are compiled by the **C++
   compiler** with `-x hip --offload-arch=gfx1200`. Pass flags through
   `CMAKE_CXX_FLAGS`, or patch the HIP CMakeLists (done below).
4. **`hipcc.bat` does not resolve its own ROCm root** when invoked from the
   venv path; it fails to find `hip/hip_runtime.h`. Driving `clang++` directly
   with explicit include/bitcode paths is simpler and is what the build uses.
5. **MSVC 14.29 STL vs clang 24.** `common/jinja/value.h` calls
   `std::function<value(const func_args&)>::target<func_hptr>()`. Because
   `_Fx` is a *function type*, `const _Fx*` decays to `_Fx*`, so clang rejects
   the internal `reinterpret_cast` from `const void*`:
   `error: reinterpret_cast from 'const void *' ... casts away qualifiers`.
   MSVC accepts it. `-fms-compatibility` does **not** help. Fixed locally by
   querying the decayed pointer type (`func_hptr_target`) instead; both call
   sites are documented upstream as unused ("we don't support function as
   object keys").

## Local source patches (both minimal, both documented in-tree)

`ggml/src/ggml-hip/CMakeLists.txt`:

```cmake
if (WIN32 AND DEFINED ENV{ROCM_DEVICE_LIB_PATH})
    add_compile_options("--rocm-device-lib-path=$ENV{ROCM_DEVICE_LIB_PATH}")
endif()
```

`common/jinja/value.h`:

```cpp
using func_hptr_target = value (*)(const func_args &);   // decayed pointer
// .target<func_hptr>() -> .target<func_hptr_target>()
```

## Build invocation

`buildchain/build_stock_hip.bat` (CPU-only; no GPU work):

```
vcvars64.bat
PATH = <rocm>/lib/llvm/bin;<rocm>/bin;tools-venv/Scripts
HIP_PATH = ROCM_PATH = <rocm>
ROCM_DEVICE_LIB_PATH = <rocm>/lib/llvm/amdgcn/bitcode
cmake -S llama.cpp-latest -B build-hip-stock -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx1200 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1200 -DCMAKE_PREFIX_PATH=<rocm> \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_HIP_COMPILER=clang++ -DLLAMA_CURL=OFF
cmake --build build-hip-stock --config Release -j 12
```

`ggml-hip` (all the HIP kernels) compiles clean with patch 1. Remaining
failure surface is host-side C++ against the older MSVC STL, not HIP.

## Next steps once `BUILD_OK`

1. `llama-server.exe --version`, `--list-devices` (expect `ROCm0`).
2. 4K prefill + 128-token decode probe on Qwen4 IQ2_XXS, compare against the
   b13077 baseline (333 tok/s prefill / 70 tok/s decode at 2,969 tokens).
3. Only if the stock build is at parity: apply fork patches / PLE work.
4. Quality note: at 32K the PLE hot-row cache is capped at ~1–2 % of wall
   (16 rows/token × 128 values ≈ 1.15 KiB), so the fork's value is prefill and
   attention kernels, not PLE residency.

## Status: builds and runs, but ~28 % slower prefill than b13077

The build succeeded and the GPU path is live:

| Check | Result |
|---|---|
| `--version` | 1.1.1-dev, Clang 24.0.0, `a48159c` |
| `--list-devices` | `ROCm0: RX 9060 XT (16304 MiB)`, `ROCm1` iGPU |
| Qwen4 load | works, 6.6 s (b13077: 29.8 s) |
| MTP | identical acceptance 0.85849 (91/106), mean len 3.53 |

Parity probe (2,969-token code prompt, 128 out, q8 KV, MTP3):

| Build | Commit | clang | Load | Prefill | Decode |
|---|---|---|---:|---:|---:|
| b13077 prebuilt | `9b2d8001a` (Dec 7) | 22.1.8 | 29.8 s | **306.5 tok/s** | **74.0 tok/s** |
| self-built | `a48159c` (Dec 12) | 24.0.0 | 6.6 s | 220.3 tok/s | 68.6 tok/s |
| self-built, f16 KV | `a48159c` | 24.0.0 | 10.7 s | 178.6 tok/s | 85.2 tok/s |

`-fa off` is not an option: context creation fails on this model.

### Why the gap (working hypothesis)

The newer tree logs, twice:

```
resolve_fused_ops: layer 3 is assigned to device ROCm0 but Flash Attention
over K/V rows is assigned to device CPU (usually due to missing support)
resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled
```

`LLM_FUSED_OP_FLASH_ATTN_KV_ROWS` has **no HIP/CUDA implementation** in this
tree (only Vulkan references it), so the fused attention for those layers is
placed on the CPU. b13077 does not log this. So the regression is most likely
new fused-op plumbing in the Dec 7 → Dec 12 range that the ROCm backend does
not implement, not the TheRock toolchain.

Test in flight: build `9b2d8001a` (the prebuilt's exact commit) with this same
toolchain. If it lands at ~306 tok/s, the toolchain is validated and the base
commit just has to be chosen deliberately. If it stays at ~220, the gap is
toolchain/ROCm-version related instead.

### Result: the gap is the toolchain, not the commit

`9b2d8001a` built with clang 24 / TheRock 10.2:

| Build | Commit | clang | Prefill | Decode |
|---|---|---|---:|---:|
| b13077 prebuilt | `9b2d8001a` | 22.1.8 | **306.5** | 74.0 |
| self-built | `9b2d8001a` | 24.0.0 | 189.4 | 72.1 |
| self-built | `a48159c` | 24.0.0 | 220.3 | 68.6 |

Same source, 38 % prefill difference → the compiler/runtime stack is the
variable. Decode barely moves (72 vs 74), which points at **large GEMM
coverage**, not at the attention kernels.

That matches the on-disk evidence:

| Runtime | rocBLAS `library/` |
|---|---|
| b13077 bundle | **891 files, 188.5 MB** (511 `.hsaco`, 221 `.dat`, 158 `.co`) |
| TheRock 10.2 devel | **110 files, 10.2 MB** (55 `.hsaco`, 55 `.dat`) |

The official bundle ships the full Tensile kernel set; TheRock's wheels ship a
small subset. Prefill is mostly big quantized GEMMs, so missing tuned kernels
fall back to slow paths and cost ~40 %.

Fix being tested: `-DGGML_CUDA_FORCE_MMQ=ON`, which uses ggml's own MMQ kernels
for quantized matmul instead of rocBLAS and sidesteps the Tensile gap.

### Result: pairing our build with the prebuilt's ROCm runtime wins

| Runtime pairing | Prefill | Decode |
|---|---:|---:|
| TheRock only, rocBLAS path | 189.4 | 72.1 |
| TheRock + `ROCBLAS_TENSILE_LIBPATH` → b13077 libs | 224.1 | 70.5 |
| TheRock only, `GGML_CUDA_FORCE_MMQ=ON` | 213.1 | 71.0 |
| **Our ggml + b13077 runtime + MMQ** | **387.4** | **90.9** |
| b13077 reference | 306.5 | 74.0 |

The winning layout is `buildchain/build-hip-9b2-bundle-mmq/`: our
`llama-server.exe`, `llama*.dll`, `ggml*.dll` built with clang 24, next to the
prebuilt's `amdhip64_7.dll`, `amd_comgr.dll`, `rocblas.dll` + full `rocblas/`
Tensile tree, `hipblas.dll`, `libhipblaslt.dll`, `rocm_kpack.dll`, `libomp.dll`.
Windows DLL search order favours the app directory, so the exe picks up that
runtime. ABI is compatible (both are HIP 7 / `amdhip64_7`).

That is **+26 % prefill and +23 % decode over b13077**, from the same model,
same flags, identical MTP acceptance. `GGML_CUDA_FORCE_MMQ=ON` adds the last
~4 % prefill / ~3 % decode on top of the full Tensile library.

Interpretation: the 40 % tax was two separate things — a thin Tensile kernel
set *and* the newer runtime's dispatch. MMQ avoids the first entirely, which is
why the bundle no longer depends on rocBLAS coverage for quantized matmul.

Open question: whether the win holds end-to-end in the agent harness, where
wall time also includes test execution and CPU-side orchestration. T3 came out
flat (39.1 s b13077 vs 39.3 s bundle, both 6/6, but token counts differed
40,437 vs 66,949) and is too small to resolve; T20 is the real test.


