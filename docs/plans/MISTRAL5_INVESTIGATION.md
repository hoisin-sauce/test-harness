# Mistral 5 (NemoChonk) local investigation — 2026-12-19

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


## Model family

Mistral released Mistral 5 Nano and Flash in preview on 2026-12-17.

| | Mistral 5 Nano | Mistral 5 Flash |
|---|---|---|
| Official repo | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | `mistralai/NemoChonk-Flash-422B-A24B-Preview` |
| Total / active params | 95.2B / 6.7B (model card also says 7B active) | 422B / 24B |
| Context | 1,048,576 tokens | 1,048,576 tokens |
| Precision / checkpoint | ~58 GiB, MXFP8 trunk + MXFP4 routed experts (packed Mistral format) | ~241 GiB, BF16 trunk + MXFP4 routed experts |
| Modalities | text + images (Pixtral vision encoder) -> text | same |
| Reasoning effort | `low` / `high` (default) / `max` | same |
| Recommended sampling | `temperature=1.0`, `top_p=1.0`, `min_p=0.005` | same |
| License | Mistral 5 Ecosystem Open-Weight License (modified MIT; MaaS or >$1B revenue requires agreement) | same |
| Reference runtime | `mistral/Mistral5-NemoChonk-Preview` vLLM fork, 1x H100/H200 or 1x Blackwell | same fork, 2-4x Blackwell or 4x H200 / 8x H100 |

Architecture from `params.json` / model card:
- Hybrid **GDP linear-attention** mixer (`n_householder=3`, 24 QK heads x 128, 24 V heads x 64, Mamba2-style output gate).
- 8 full **DSA sparse-MQA** layers: 16 Q heads / 1 KV head, head_dim 256, NoPE, indexer top-k 2048,
  4 indexer heads x 128, FP8 indexer.
- **MoE** on 28 of the 44 stored blocks: 512 routed experts (top-10) + 1 shared expert,
  expert hidden 4096, latent dim 768, squared-ReLU with tanh clamp, normalized-sigmoid routing
  with router biases, shortcut MoE + 3 wide residuals.
- **Built-in 3-token MTP** layer (not present in the AtomicChat IQ1_S GGUF).
- Vocab 262,144 (`tekken.json` / n4-v6 tokenizer).

Official benchmarks (model card):
- AA Intelligence Index: Nano **35.7** (Max), Flash 40.4; Nano beats Qwen4-35B-A3B (24.7)
  and Inkling 2 Small (30.7).
- Nano: Terminal-Bench 4.1 **32.8**, FrontierCode 2.0 **28.2**, AA-Briefcase **54.6**,
  CritPt v2 Hard **40.0**.
- vLLM reference repo math scores on GB300: GSM8K 97.0, AIME25 94.2, AIME24 96.7.

## Hardware and quant selection

Local machine:
- GPU: **AMD Radeon RX 9060 XT 16GB** (RDNA4 `gfx1200`, ~15.9 GiB usable).
- RAM: **31.11 GiB total** (about 21 GiB free after stopping the OpenCode Qwen server;
  total will be shared with the OS and build).
- CPU: 8 logical cores. Disk free: ~66 GiB before download completion (Z:).

Available NemoChonk GGUFs (smallest non-uncensored builds):

| Quant | Size | Notes |
|---|---:|---|
| AtomicChat `IQ1_S` | 23.91 GB (22.27 GiB) | selected; 50 IQ1_S routed expert tensors, some Q2_K/IQ2_XXS fallback blocks, Q8 non-experts; **experimental** (8/10 short prompts exact; translation failed) |
| Unsloth `UD-IQ2_XXS` | 26.76 GB (24.92 GiB) | smallest higher-quality dynamic quant, no MTP inside; plus 3.3GB mmproj / 5.1GB MTP optional |
| Xylolabs `IQ1_S` (uncensored) | 21.53 GB | modified model, not used |
| AtomicChat `IQ2_XXS` | 28.95 GB | tested 5/5 short prompts exact |
| AtomicChat `MXFP4_MOE` | 53.38 GB | reference quant, not fit |
| official MXFP4 safetensors | ~58 GiB / 4 shards | reference runtime vLLM; not fit |

`IQ1_S` (23.91 GB) is the only non-modified quant that plausibly fits with
system RAM + CPU expert offload + GPU for non-expert tensors. It does **not**
include an MTP head and is explicitly marked experimental by AtomicChat.

## Kernel and runtime optimisations

### Official vLLM fork (NVIDIA only)
The reference fork includes:
- **FlashInfer CuTe-DSL W4A8 MoE** kernels on Blackwell (`SM100/103`),
  **Humming** kernels on Hopper (`SM90`).
- Compiled **FlashMLA sparse-MQA** kernels on Blackwell; Triton sparse-MQA fallback
  on Hopper/precompiled wheel.
- Hybrid GDP: cuDNN Frost prefill on Blackwell; FLA on Hopper.
- KV cache defaults to `fp8_ds_mla` (`block_size=64`).
- Auto-detected MXFP8/MXFP4 quantization, built-in 3-token MTP, Mistral reasoning/tool parsers.

This path is not usable here: it requires NVIDIA CUDA 13 + Blackwell/Hopper GPUs.

### llama.cpp master support (our path on AMD)
Checked out upstream `ca6e2e46` (2026-12-19) in `buildchain/llama.cpp-mistral5`
and built a HIP `gfx1200` binary in `buildchain/build-hip-mistral5`:
- `#35028` merged 2026-12-17: NemoChonk Nano/Flash architecture support
  (converter, tensor mapping, graph, mtmd vision).
- `#35052` merged 2026-12-18: built-in MTP GGUF support (loads MTP head from the
  same file; `--spec-type draft-mtp` without `-md`).
- `#35206` merged 2026-12-19: NemoChonk recurrent rollback for GDP layers
  (removes checkpoint restores after rejected drafts). Bench: M2 47.27 -> 55.59 tok/s
  (+17.6%), m5-1 53.43 -> 58.90 tok/s (+10.2%); DGX Spark also tested.
- `#32741` merged 2026-12-18: CUDA/HIP sparse tile FlashAttention masking
  optimisation tuned for RDNA3/4 + CDNA1 (commenters report up to ~2x prefill
  at 128K on RDNA2).
- `#35176` **open** (not merged at our HEAD): pass `indexer_top_k` as `n_kv_max`
  for NemoChonk so the sparse FlashAttention path activates instead of dense
  O(N^2) attention. Author reports 4x P40 at 100K: prefill 226 -> 404 tok/s,
  decode 16.5 -> 27.7-33.9 tok/s, and exact retrieval at 100K/300K after a
  local sm_61 sparse-tile patch. On master, NemoChonk uses dense attention.
- `#35124` **open**: vectorise `gated_delta_net_cuda` loads/stores
  (`float4`/`uint2`); measured 1.03-1.46x GDN speed on RTX 4060, no HIP result yet.
- `#35165` **open**: tensor parallelism (`-sm tensor`) for NemoChonk; multi-GPU.
- Known **ROCm bug #35129** (open): on RDNA4 (RX 9070 XT / R9700, Linux ROCm),
  NemoChonk + FlashAttention on after ubatch 64 corrupts reasoning/output
  ("reasoning falls off a cliff"); still reproduced after #32741. Test with
  `-fa off` / short ubatch / sanity checks before trusting output.

Useful llama.cpp MoE offload flags:
- `--cpu-moe` / `-cmoe`: keep all MoE expert tensors on CPU.
- `--n-cpu-moe N` / `-ncmoe N`: keep expert weights of first N layers on CPU.
- `--moe-cache-mib N`: GPU cache for CPU-kept experts (hot expert paging).
- `--moe-cache-cpu-share F`: fraction of cache misses computed on CPU.
- `--moe-cache-fit`: auto-pick cache/threads/ubatch from free memory.

## Community benchmark comparisons

| Hardware / backend | Quant / config | Decode | Prefill / notes |
|---|---|---:|---|
| NVIDIA GB10 (DGX Spark), official/vLLM? | Mistral 5 Nano | **36.1 tok/s** (sd 0.01) | 1,028-1,059 tok/s prefill, 262K context, 45/45 15 tasks at high reasoning |
| M3 Max 128GB, Metal llama.cpp (PR #35028) | NemoChonk | 25.40 baseline / **28.64 MTP** | longest verified 128K baseline, 64K with MTP |
| M2/m5-1, Metal llama.cpp (PR #35206) | MXFP4 target + MTP | 47.27 -> **55.59** / 53.43 -> **58.90** | recurrent rollback removes checkpoint restores |
| 4x Tesla P40, sparse patch (PR #35176) | MXFP4, 100K ctx | 16.5 -> **27.7-33.9** | 226 -> **404 tok/s** prefill; exact 100K/300K retrieval |
| 2x Intel Arc Pro B70, SYCL (PR #35165) | UD-Q4_K_XL 49.7GB | layer 59.12 / tensor 31.89 | pp512 1278 / 1357 tok/s; MTP acceptance 71.8% |
| CPU only, 12 vCPU (Medium) | IQ2_M 37GB | ~5 tok/s | 137s to first English answer; Korean failed |
| RX 9070 XT 16GB + 32GB RAM (community snippet) | 16GB offload | 31.9 tok/s claimed, 11/12 long runs unreliable | secondary/unverified |

Takeaway: the model is genuinely frontier-strong and fast when all weights are
on GPU (H100/H200/B200 or 128GB unified Mac). On a 16GB card the expert offload
path is the limiting factor; official kernels do not support AMD, so our best
path is llama.cpp HIP master + MoE cache/offload + MTP if a sidecar is present.

## Local setup and benchmark results

### Built assets
- Source tree: `buildchain/llama.cpp-mistral5` (upstream master `ca6e2e46`, sparse checkout).
- HIP build: `buildchain/build_mistral5.bat` -> `buildchain/build-hip-mistral5/bin/llama-server.exe`
  (+ `llama-bench.exe`, `llama-quantize.exe`, etc.), built with TheRock ROCm SDK clang
  and `gfx1200`; local compile fix applied to `common/jinja/value.h` (MSVC STL
  `std::function::target` const-cast issue under clang-cl, same fix as llama.cpp-latest).
- CPU-only build: `buildchain/build_mistral5_cpu.bat` -> `buildchain/build-cpu-mistral5`
  for validation without touching the GPU.
- Model: `models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-IQ1_S/NemoChonk-Nano-95B-A7B-Preview-IQ1_S.gguf`
  (AtomicChat IQ1_S, 23,913,363,968 bytes, downloaded in 495 s).
- Chat template: `buildchain/mistral5/mistralai-NemoChonk.jinja` (copied from llama.cpp master).
- Server wrapper: `tools/_mistral5_server.py`; probe: `tools/_mistral5_bench.py`.

### GGUF inspection (stdlib/gguf-py, no inference)
From `tools/_mistral5_gguf.py`:
- Architecture `nemochonk`, **40 blocks**, 1048 tensors, total **22.25 GiB**.
- 512 experts, top-10 active, 1 shared; `indexer_top_k=2048`; head_dim 256.
- **Routed expert weights: 56 tensors = 18.45 GB (17.18 GiB)** — 28 MoE blocks x 512 experts.
- **Non-expert weights: ~5.4 GB (5.1 GiB)** — attention 2.05 GB, emb/output 1.98 GB,
  shared expert 0.75 GB, dense FFN 0.46 GB, router 0.18 GB, GDP/SSM 0.02 GB, DSA indexer 0.02 GB.
- Quant types: IQ1_S 15.73 GB, Q8_0 5.26 GB, IQ2_XXS 1.66 GB, Q2_K 1.06 GB, F32 0.19 GB.
- **No MTP/nextn tensors** in this file (MTP sidecar needed for speculative decoding).

This split is ideal for 16GB VRAM + 31GB RAM: put non-experts (~5.1 GiB) + KV + some
expert cache/layers on GPU, and ~17.2 GiB routed experts in host RAM via `--cpu-moe`
or `--n-cpu-moe`. GPU VRAM budget leaves ~10 GiB free for KV and MoE cache / some MoE layers.

### CPU-only validation (while GPU queue was busy)
CPU-only clang build (`build-cpu-mistral5`, `-ngl 0 -c 2048 -b 64 -ub 64 -fa off -t 4`,
chat template + `--reasoning-effort low`) loaded and served the IQ1_S file:
- Raw `/completion`: 16 tokens at **5.00 tok/s** (3.0 s decode; 7.1 s wall).
- `/v1/chat/completions`: prompt 28 tokens; **32 completion tokens at 4.77 tok/s**,
  wall 11.55 s, `finish_reason=stop`.
  - `content = "391"` (correct for `17*23`)
  - `reasoning_content` non-empty (94 chars), separated by the NemoChonk template.
- `llama-server.exe` working set reached 12.53 GiB during the CPU run (mmap partial
  residency); the process was then stopped to free RAM for the GPU suite.
This matches the published CPU-only community result (~5 tok/s, 12 vCPU) and confirms
the IQ1_S quant + NemoChonk template/reasoning pipeline are functional despite being
an experimental quant.

### GPU benchmark suite 1 (default toolkit flags, 8192 ctx)
Script: `tools/_mistral5_suite.py`, results: `buildchain/mistral5/suite1/suite_results.json`,
logs: `buildchain/mistral5/suite1/*.log`. gpuq job `job-f2ca0534` succeeded in 5m21s.
Raw `/completion` timing (temperature 0, top_k 1):
- `short`: 14-token prompt, 96-token decode.
- `long4k`: 4202-token prompt (crosses DSA top-k 2048), 32-token decode.
- `chat`: `What is 17*23? Reply with only the number.` with reasoning effort low.

| Config | Load s | short decode | long4k prefill | long4k decode | chat decode | chat |
|---|---:|---:|---:|---:|---:|---|
| `--cpu-moe -ub 128` (baseline) | 52.99 cold | 20.76 | 216.5 | 20.76 | 20.52 | 391, reasoning OK |
| `--n-cpu-moe 32 -ub 128` | 10.55 | 22.84 | 244.6 | 22.62 | 22.35 | 391 |
| `--n-cpu-moe 28 -ub 128` | 10.57 | 24.38 | 271.2 | 23.94 | 23.89 | 391 |
| `--cpu-moe --moe-cache-mib 4096` | 10.59 | 22.80 | 262.3 | 22.26 | 21.00 | 391 |
| `--cpu-moe --moe-cache-mib 6144` | 10.57 | 22.63 | 258.5 | 22.09 | 21.21 | 391 |
| `--cpu-moe -ub 256` | 10.58 | 21.13 | 318.2 | 20.81 | 20.53 | 391 |
| `--cpu-moe -ctk q8_0 -ctv q8_0 -ub 128` | 10.57 | 21.14 | 225.1 | 20.77 | 20.56 | 391 |

All configs produced identical correct `391` content and 94-char reasoning; **no ROCm
FlashAttention corruption was observed at 128/256 ubatch on this RDNA4 system**, though
issue #35129 remains open (long context / other ubatches still unverified).
`--moe-cache-mib` did not beat static layer split on this short 28-layer MoE; static
GPU experts were faster and simpler.

### GPU benchmark suite 2 (stronger offload / ubatch tuning)
Results: `buildchain/mistral5/suite/suite_results.json`, job `job-29c85f70` (3m49s).

| Config | Load s | short decode | long4k prefill | long4k decode | chat decode | Notes |
|---|---:|---:|---:|---:|---:|---|
| `--n-cpu-moe 28 -ub 256 -b 2048` | 10.59 | 24.19 | 372.0 | 23.81 | 23.73 | 391 |
| `--n-cpu-moe 24 -ub 256 -b 2048` | 10.60 | 25.74 | 397.0 | 25.25 | 25.26 | 391 |
| `--n-cpu-moe 24 -ub 512 -b 2048` | 10.62 | 26.06 | 505.3 | 25.39 | 25.42 | 391 |
| **`--n-cpu-moe 22 -ub 512 -b 2048`** | 10.56 | **27.26** | **528.2** | **26.57** | **26.27** | **best tested, 391** |
| `--n-cpu-moe 28 --load-mode none` | FAIL rc 3221226505 | - | - | - | - | crashes during load |
| `--cpu-moe --load-mode none` | FAIL rc 3221226505 | - | - | - | - | crashes during load |
| `--cpu-moe --moe-cache-fit -ub 256 -b 2048` | 34.74 | 26.83 | 389.3 | 26.00 | 23.58 | auto cache; 391 |
| `--n-cpu-moe 24 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048` | 10.58 | 26.20 | 505.9 | 25.36 | 25.49 | q8 KV neutral |

Key local results on RX 9060 XT 16GB with IQ1_S:
- Best measured: **27.3 tok/s decode**, **528 tok/s prefill at 4.2K context**, **26.3 tok/s chat**.
- vs baseline all-CPU experts: decode **+28%**, prefill **+144%**, load 53s -> 10.6s warm.
- GPU holds non-experts + last 13 MoE layers (`--n-cpu-moe 22` => 13 layers kept on GPU
  out of 28); CPU keeps first 22 layers' experts in RAM mmap.
- `-ub 512 -b 2048` is a large prefill win (**+49%** vs ub256); decode nearly unchanged.
- q8_0 KV is neutral vs f16 (25.4 vs 25.4) unlike older ROCm q8 dequant penalty.
- `--load-mode none` (suggested by mmap warning) crashed at startup in this build.
- MoE cache mode (`--moe-cache-mib` / `--moe-cache-fit`) works but static GPU layer
  placement (`--n-cpu-moe`) is faster on this short-context 28-expert-layer model.
- Compare to community: DGX Spark GB10 36.1 tok/s; M3 Max 28.6-35.4; RX 9070 XT
  16GB claim 31.9 tok/s (unverified). Our 9060 XT at 26-27 tok/s decode is in line
  with ~1/2 the 9070 XT shader count and 32GB host RAM/CPU-expert bandwidth limits.

### Suite 3: PR #35176 sparse-MQA patch + ncmoe sweep
Applied the open PR #35176 (`indexer_top_k` -> `n_kv_max` so NemoChonk uses sparse
FlashAttention instead of dense O(N^2)); incremental rebuild succeeded. Results in
`buildchain/mistral5/suite3/suite_results.json` (job `job-cccd03d5`, 1m40s):

| Config | short dec | long4k prefill | long4k dec | chat dec | output |
|---|---:|---:|---:|---:|---|
| sparse `--n-cpu-moe 22 -ub 512 -b 2048` | 25.91 | 520.0 | 25.72 | 25.31 | 391 |
| sparse `--n-cpu-moe 20 -ub 512 -b 2048` | 28.09 | 543.0 | 27.16 | 27.25 | 391 |
| sparse `--n-cpu-moe 18 -ub 512 -b 2048` | **29.86** | **579.7** | **28.73** | **29.02** | 391 |

At 4.2K context the sparse patch gave no measurable win (ncmoe22 25.9 vs unpatched
27.3 decode, 520 vs 528 prefill — within noise/possibly slower); attention is not
yet the bottleneck at 4K with CPU expert offload. All chat/reasoning outputs stayed
identical (`391`, 94-char reasoning), so the patch did not corrupt this path.
No claim beyond 4K context is made; 16K-32K tests would need a larger context and
tighter VRAM budget.

### Suite 4: pushing GPU MoE layers until spill
Results in `buildchain/mistral5/suite4/suite_results.json` (job `job-0f1854cc`):

| Config | short dec | long4k prefill | long4k dec | chat dec |
|---|---:|---:|---:|---:|
| `--n-cpu-moe 18 -ub 1024 -b 2048` | 29.21 | 268.9 | 28.19 | 28.37 |
| `--n-cpu-moe 16 -ub 512 -b 2048` | **30.04** | 264.9 | **28.96** | **29.16** |
| `--n-cpu-moe 14 -ub 512 -b 2048` | 23.75 | 275.7 | 22.76 | 23.39 |
| `--n-cpu-moe 12 -ub 512 -b 2048` | 20.32 | 270.9 | 19.69 | 15.27 |

The sweet spot is **`--n-cpu-moe 18` with `-ub 512`**; moving to 16 buys ~0.5%
decode but VRAM spill halves prefill (580 -> 265 tok/s), and 14/12 spill heavily.
`-ub 1024` also hurts prefill at this tight VRAM budget.

### Suite 5: MTP speculative decoding (sidecar)
Downloaded `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (3.53 GB) from
`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`. Results in
`buildchain/mistral5/suite/suite_results.json` (job `job-36749bb4`):

| Config | short dec | long4k prefill | long4k dec | chat dec | output |
|---|---:|---:|---:|---:|---|
| no MTP, `--n-cpu-moe 18 -ub 512 -b 2048` | 29.40 | **579.9** | 28.49 | **28.52** | 391 |
| **MTP-3 + `--n-cpu-moe 20 -ub 512 -b 2048 --spec-draft-cpu-moe`** | **43.58** | 459.1 | **36.45** | 25.62 | 391 |
| MTP-3 + ncmoe 18 + draft CPU | 14.98 | 271.9 | 11.26 | 8.03 | 391 |
| MTP-3 + ncmoe 28 + draft GPU | 22.83 | 268.8 | 16.01 | 9.05 | 391 |

MTP-3 with draft experts kept on CPU and the target at ncmoe20 is the fastest raw
decode: **43.6 tok/s short / 36.5 tok/s at 4K context** (vs 29.4/28.5 no MTP; vs 20.8
baseline all-CPU), at the cost of prefill dropping from 580 to 459 tok/s and short
chat dropping 28.5 -> 25.6. At ncmoe18, adding the draft model causes heavy
VRAM/CPU contention and collapses decode to ~15; draft-GPU at ncmoe28 also loses.
All four produced the same `391` answer and 94-char reasoning.

Best observed configurations on this RX 9060 XT 16GB / 31GB RAM:
- **Highest throughput / raw generation:** MTP-3 + `--n-cpu-moe 20 --spec-draft-cpu-moe -ub 512 -b 2048 -fa on -ctk f16 -ctv f16`: **43.6 tok/s short, 36.5 tok/s at 4K, 459 tok/s prefill**.
- **Best chat reasoning / safer VRAM:** no MTP + `--n-cpu-moe 18 -ub 512 -b 2048`: **28-29 tok/s chat/decode, 580 tok/s prefill**.
- **CPU-only fallback:** 5 tok/s raw, 4.8 tok/s chat; correct reasoning output.
- Avoid `--load-mode none` (crash rc 3221226505) and pushing `--n-cpu-moe` below 18.

### Recommended local server command (MTP-best)
```powershell
Z:\gpu-schedule\bin\gpuq.cmd submit --name mistral5-nano --vram 14000 --timeout 43200 ^
  --cwd Z:\ivy-harness\research\bench\whack-arch -- ^
  Z:\ivy-harness\research\.venv314\Scripts\python.exe tools\_mistral5_server.py ^
  -m Z:\ivy-harness\research\bench\whack-arch\models\mistral5-nano\NemoChonk-Nano-95B-A7B-Preview-IQ1_S\NemoChonk-Nano-95B-A7B-Preview-IQ1_S.gguf ^
  -ngl 99 -dev ROCm0 -mg 0 --fit off -c 8192 -b 2048 -ub 512 -np 1 -fa on -ctk f16 -ctv f16 ^
  --n-cpu-moe 20 -md Z:\ivy-harness\research\bench\whack-arch\models\mistral5-nano\mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf ^
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-cpu-moe ^
  --jinja --chat-template-file Z:\ivy-harness\research\bench\whack-arch\buildchain\mistral5\mistralai-NemoChonk.jinja ^
  --reasoning-effort low --host 127.0.0.1 --port 8095 -t 8 -tb 8
```
Recommended client sampling (model card): `temperature=1.0`, `top_p=1.0`,
`min_p=0.005`; `chat_template_kwargs.reasoning_effort` = `low|high|max`.
For chat/reasoning-only use, drop `-md`/`--spec-*` and use `--n-cpu-moe 18` for
more chat tokens/s and better prefill.

### Practical caveats
- `IQ1_S` is experimental and only 23.9 GB; it fits comfortably by offloading 17.2 GiB
  of experts to 31GB RAM. Higher-quality `IQ2_XXS` at ~28.95 GB likely does not fit
  comfortably with OS/other apps on this 31GB machine (its CPU-only RSS was measured
  ~34.7 GiB in public tests at IQ2_M); would need 64GB RAM or a larger GPU.
- Official vLLM fork's Blackwell/Hopper kernels are NVIDIA-only; on AMD our best path
  is upstream llama.cpp HIP with MoE offload/MTP. The open PR #35176 sparse-MQA patch
  did not help at 4K in our test; known ROCm issue #35129 still warrants long-context
  validation.
- Vision needs the separate ~1.8-3.4GB mmproj file; text-only was tested here.

## Sources
- https://mistral.ai/news/mistral-5/
- https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
- https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/raw/main/params.json
- https://github.com/mistral/Mistral5-NemoChonk-Preview (README, vLLM fork)
- https://github.com/ggml-org/llama.cpp/pull/35028 (NemoChonk support)
- https://github.com/ggml-org/llama.cpp/pull/35052 (built-in MTP)
- https://github.com/ggml-org/llama.cpp/pull/35206 (recurrent rollback perf)
- https://github.com/ggml-org/llama.cpp/pull/32741 (RDNA3/4 sparse FA mask)
- https://github.com/ggml-org/llama.cpp/pull/35176 (sparse n_kv_max, open)
- https://github.com/ggml-org/llama.cpp/pull/35124 (GDN vectorize, open)
- https://github.com/ggml-org/llama.cpp/pull/35165 (tensor parallel, open)
- https://github.com/ggml-org/llama.cpp/issues/35129 (ROCm FA corruption, open)
- https://github.com/ggml-org/llama.cpp/issues/35027 (initial support analysis)
- https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF
- https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF
- https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF
