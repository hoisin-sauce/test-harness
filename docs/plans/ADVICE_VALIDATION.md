# Validation of the local-LLM advice (RX 9060 XT 16 GB / 32 GB RAM)

> **Status:** historical research evidence, not onboarding or current operating
> rules. Start with `docs/ONBOARDING.md`, `AGENTS.md`, and `docs/CODE_QUALITY.md`. Any
> harness/code change follows those standards (generic-only core,
> compatibility preservation, regression tests, no new broad exception
> handlers, green CPU/purity/ratchet/task-lint gates; `gpuq` for live GPU/model
> runs).

Source: `C:\Users\Clancy\Downloads\local-llm-opencode-conversation.txt`
Validated: 2026-11-28 on the actual machine.

## Verdict

The two-tier strategy (heavy MoE + fast dense, 32K context, q8 KV, FA) is
directionally sound. Several concrete claims are wrong or environment-specific:

1. **The supplied `opencode.json` is V1-shaped and schema-invalid** for a custom
   local model: `provider` and `small_model` are deprecated in V2, and
   `small_model` only accepts catalog model IDs, not `local-fast/qwen2.5-coder-14b`.
   Corrected V2 config below.
2. **Qwen2.5-Coder-14B has a native 32,768-token context**, not 64K. `-c 65536`
   requires YaRN/rope extension and is borderline on 16 GB.
3. **The 14B "35–65 tok/s" range is too high.** Measured on this machine:
   **25.93 tok/s** (pp512 966 tok/s). The 9B Q4 is 44.5 tok/s, so the 14B is
   not the best fast tier here.
4. **The 30B Q4 hybrid "15–25 tok/s" is not reproduced.** With `--n-cpu-moe`
   24 and 12 the measured tg128 was **0.58 and 1.10 tok/s**; 8 layers/16
   threads timed out after 15 minutes. The CPU-MoE path in the current HIP
   build (b12128) is effectively unusable. The 35B IQ2 full-VRAM (79.96 tok/s)
   is the better heavy profile until a newer Vulkan/ROCm build is tested.
5. **24 GB "28B Q4 at 64K–131K" is optimistic** for high-KV models such as
   Qwen3.8-27B: 266 MB/1K FP16 (133 MB/1K q8), so 64K q8 alone is ~8.3 GiB
   on top of ~16–17 GiB Q4 weights.
6. **35B 262K on a 32 GB RTX 5090 is quant-dependent.** 35B Q4_K_M is 20.61 GiB
   and 262K q8 KV is ~10.5 GiB, already ~31 GiB before buffers; only a smaller
   quant (IQ4_XS/IQ2) leaves headroom.
7. **Prefill estimates are optimistic.** Measured 35B prefill is 1.86–2.05K tok/s
   at 4K/16K; 64K is ~32 s, not 10–30 s, and a 14B on 16 GB is slower.
8. **Vulkan-vs-ROCm is environment-specific.** This machine's HIP build works
   (`-fa on`, q8 KV) and is the measured stack; Vulkan is not required.
9. **Inkling 2 Mini is real and promising but not runnable on the current
   build.** The current llama.cpp is build 12128 (2026-11-05) and has no
   `inkling2` architecture; the model was released 2026-11-20. Latest llama.cpp
   (2026-11-27) does support `inkling2_loop`.

## Hardware (confirmed)

- AMD Radeon RX 9060 XT 16 GB, 128-bit GDDR6 20 Gbps = **320 GB/s** (AMD spec).
- System RAM: **31.1 GiB** usable (32 GB class).
- Current inference stack: `llama.cpp` HIP build 12128, commit d7b289683,
  `llama-server` with `-fa on`, `-ctk q8_0 -ctv q8_0`, `--n-cpu-moe` available.

The NVIDIA TITAN RTX 24 GB / 672 GB/s and RTX 5090 claims were **not
hardware-tested** here (no such cards). Their dense/MoE speed and batching
ranges are consistent with memory-bandwidth math, but remain spec-based.

## Actual model sizes / KV budgets

| Model | Q4 file | Layers / KV heads / dim | KV per token FP16 | 32K q8 KV | 16 GB fit |
|---|---:|---|---:|---:|---|
| Qwen2.5-Coder-14B | 8.37 GiB | 48 / 8 / 128 | 192 KiB | 3.0 GiB | full VRAM at 32K |
| Qwen3-Coder-30B-A3B | 17.28 GiB | 48 / 4 / 128 | 96 KiB | 1.5 GiB | needs `--n-cpu-moe` |
| Qwen3.6-35B-A3B | 20.61 GiB | 40 / 2 / 256 | 80 KiB | 1.25 GiB | needs `--n-cpu-moe` |
| Qwen3.5-9B (measured) | 5.56 GiB | 32 / 4 / 256 | 128 KiB | 2.0 GiB | full VRAM |
| gpt-oss-20b | 11.28 GiB | 24 (12 full) / 8 / 64 | 24 KiB | 0.75 GiB | full VRAM |

- The 35B q8 KV calculation matches the measured server exactly: 10.73 GiB
  weights + 1.25 GiB KV ≈ 11.98 GiB peak at 32K.
- The 14B native context is 32,768; 64K is not native.
- gpt-oss-20b 1M context ≈ 24 GiB FP16 / 12 GiB q8 KV; the advice's 25/13 GB
  and 48 GB GPU recommendation are correct.

## Measured speeds on this machine

| Model | Quant | c1 decode | Notes |
|---|---|---:|---|
| Qwen3.6-35B-A3B | IQ2_M 10.73 GiB | **79.96 tok/s** | full VRAM, 32K q8 |
| Qwen3.5-9B | Q4_K_XL 5.56 GiB | **44.54 tok/s** | full VRAM |
| gpt-oss-20b | MXFP4 11.28 GiB | **85.14 tok/s** | full VRAM |
| Qwen3-4B patcher | Q4_K_M 2.33 GiB | **72.85 tok/s** | full VRAM |
| Qwen3.8-27B | Q2_K_XL 9.27 GiB | 5.36 tok/s | too slow |
| Qwen2.5-Coder-14B | Q4_K_M 8.37 GiB | **25.93 tok/s** | pp512 966 tok/s, full VRAM |
| Qwen3-Coder-30B-A3B | Q4_K_M 17.28 GiB | **0.58–1.10 tok/s** | `--n-cpu-moe` 24/12; not viable |

### Measured 14B result

```
llama-bench -m Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf \
  -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -p 512 -n 128 -r 3
pp512  966.02 ± 38.56 tok/s
tg128   25.93 ±  4.40 tok/s
```

The advice's "35–65 tok/s" is wrong for this card: 25.9 tok/s is below its
lower bound. The 9B Q4 (44.5 tok/s) is both faster and already validated, so
the 14B is not the best "fast" tier here.

### Measured 30B hybrid result

```
llama-bench -m Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf \
  -dev ROCm0 -ngl 99 -ncmoe 24 -fa on -ctk q8_0 -ctv q8_0 -p 512 -n 128 -r 3
pp512  238.32 tok/s
tg128    0.58 tok/s
```

At `-ncmoe 12`: pp512 302.22, tg128 **1.10 tok/s**. At `-ncmoe 8 -t 16`
the benchmark did not finish within 15 minutes. The advice's "15–25 tok/s"
is not reproduced; the CPU-MoE path in this HIP build (b12128) is effectively
unusable. The existing 35B IQ2 **full-VRAM** profile (79.96 tok/s) is far
better than the Q4 hybrid; a newer Vulkan/ROCm build may fix the offload path,
but that is unverified. Caveat: this is a `llama-bench` result on build
b12128, not a `llama-server` run; a newer runtime could behave differently.

The advice's "gpt-oss 35–65 tok/s" understates the measured 85 tok/s. The
advice's "14B 35–65" upper bound is above the bandwidth ceiling.

## OpenCode config: V1 vs V2

The advice's config uses:
- `provider` (V2: `providers`; `provider` is deprecated)
- `npm` (V2: `package`)
- `options` (V2: `settings`)
- `small_model` (deprecated; custom local model IDs are rejected by the schema)

Schema validation against `https://opencode.ai/config.json`:

```
advice_v1.json SCHEMA_INVALID  'local-llama-fast/qwen2.5-coder-14b' is not one of [catalog model IDs...]
  deprecated top-level: provider
  deprecated top-level: small_model
advice_v2.json SCHEMA_VALID
```

Corrected V2 config (saved as `agent/advice_v2_opencode.json`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "local-heavy/qwen3-coder-30b",
  "providers": {
    "local-heavy": {
      "name": "Local llama.cpp Heavy",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "qwen3-coder-30b": {
          "name": "Qwen3-Coder-30B-A3B (hybrid VRAM/RAM)",
          "limit": { "context": 32768, "output": 8192 },
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] }
        }
      }
    },
    "local-fast": {
      "name": "Local llama.cpp Fast",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8081/v1" },
      "models": {
        "qwen2.5-coder-14b": {
          "name": "Qwen2.5-Coder-14B (VRAM only)",
          "limit": { "context": 32768, "output": 8192 },
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] }
        }
      }
    }
  },
  "agents": {
    "fast": {
      "description": "Fast local subagent for build loops and quick edits",
      "mode": "subagent",
      "model": "local-fast/qwen2.5-coder-14b"
    }
  }
}
```

## Inkling 2 Mini

- Thinking Machines Lab, 2026-11-20, Apache 2.0.
- 26.4B total / 3.4B active / **5.4B effective per token** (middle 12 layers
  looped 3×); 24 layers, 8/128 experts, hybrid local/global attention,
  1M context, multimodal.
- Native checkpoint 18.19 GiB + mmproj; GGUF sizes: IQ1 7.5, Q2 8.5, IQ3 10.9,
  Q3_K_XL 12.7, IQ4_XS 14.65, Q4_K_M 15.47, Q4_K_XL 16.42, Q8 25.9 GiB.
- KV: 4 global layers × 8 KV heads × 128 dim = **16 KiB/token FP16** (8 KiB
  q8), plus a 1K sliding window; 32K q8 ≈ 0.25 GiB, 128K ≈ 1 GiB, 1M ≈ 8 GiB.
- 16 GB fit: **Q3_K_XL 12.7 GiB** plus q8 KV gives ~14.45 GiB at 32K,
  ~14.7 GiB at 64K, ~15.2 GiB at 128K (tight). **Q4_K_M 15.47 GiB leaves no
  room** for KV/OS; IQ4_XS 14.65 GiB is also too tight; Q2_K_XL (8.51 GiB)
  can reach 256K.
- Runtime: current llama.cpp **b12128 (2026-11-05)** has no `inkling2` strings;
  latest llama.cpp (2026-11-27) has `LLM_ARCH_INKLING2_LOOP`. A rebuilt
  HIP/Vulkan server is required before testing. ROCm/HIP compatibility is
  unverified; the model card lists NVIDIA/Apple stacks, not AMD.
- Capability: leads <100B open weights on DeepSWE v1.1 (48.2%) and Vals Index
  v2.2 (46.5%), strong agentic coding; limitations include repetitive reasoning
  loops and less reliable tool use. It is a plausible **heavy coder/planner**
  candidate after a Q3 GGUF + latest runtime test, not a drop-in today.
  If a Q3_K_XL + 64K test reaches ~20+ tok/s and holds the T40/T100 quality,
  it could replace the 35B IQ2 as the heavy tier with much longer context.

## What remains to measure

- Inkling 2 Mini Q3_K_XL: requires a newer llama.cpp build; then 8K/16K/64K
  c1, prefill, VRAM, and a task comparison.
- A full-VRAM Q3_K_XL build of Qwen3-Coder-30B-A3B is a likely better 30B
  alternative to the failed Q4 hybrid; untested.

The 14B/30B benchmarks are complete. The advice's fast tier and hybrid heavy
tier should be revised for this machine: use Qwen3.5-9B Q4 (44.5 tok/s) as the
fast tier and Qwen3.6-35B-A3B IQ2 full-VRAM (80 tok/s) as the heavy tier until
a working Inkling or Q3 30B profile is demonstrated.
