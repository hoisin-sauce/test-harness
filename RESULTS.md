# Measured results and evidence

> **Engineering standard:** results/evidence log. Any harness/code change
> derived from these measurements follows `AGENTS.md` / `CODE_QUALITY.md`
> (generic-only core, compatibility/contract preservation, regression tests for
> failures, no new broad exception handlers, green `tools/run_cpu_checks.py`/
> purity/ratchet/task lint; `gpuq` for live GPU/model runs and honest
> provenance). Do not rewrite prior evidence; append new results.

All commands run on the local RX 9060 XT / Windows machine. Local inference only.

## Environment

- Python 3.12.10 venv in `whack-26/.venv`; pandas 3.1.1, numpy 2.5.4,
  scipy 1.18.1, scikit-learn 1.9.1, statsmodels 0.15.0.
- `pytest --collect-only`: **1,411 tests collected** (UI tests skipped without
  PyQt6). `pytest tests/test_config.py`: **24 passed**.
- Full non-UI/live suite: **1,411 passed, 10 skipped, 6 xfailed in 386.93 s**
  with the local provider changes (`results/full-suite.txt`).

## Local-only product seam

- Added `LocalLLMClient` to `whack26/llm.py`, `local` to `LLM_PROVIDERS`,
  local settings, `build_llm_client`, and doctor probing.
- `pytest tests/test_local_llm.py tests/test_config.py tests/test_deepseek_client.py tests/test_gemini_clients.py`:
  **43 passed**.
- `pytest tests/test_doctor.py`: **17 passed**.
- End-to-end local JSON:
  `LocalLLMClient(... qwen35b ...).generate_json(...) -> {'ok': True, 'role': 'qa'}`.
- Local embeddings: **2 vectors × 256 dims, L2 norm 1.0**.
- `whack26 doctor --skip-network` with local providers:
  `PASS Local LLM qwen35b responded in 0.6s`,
  `PASS Local embeddings local@256 in 0.6s`,
  no cloud keys required.

## Hillclimb A/B (Qwen3.6-35B IQ2, 32K q8, 3 reps)

| Config | c1 | Prefill 4K/16K | 4K decode | Peak | Result |
|---|---:|---:|---:|---:|---|
| base ub512 | 77.81 | 1,822/1,815 | 60.93 | 11.75 | OK |
| **ub1024 b4096** | **79.96** | **1,862/2,048** | 58.22 | 11.98 | **best** |
| ngram-mod | 53.88 | 1,724/1,752 | 49.81 | 11.74 | hurts novel prompts |
| draft-mtp | — | — | — | — | fails: no MTP layers |
| FA auto | 8.78 | 1,754/1,827 | 65.76 | 11.75 | cold/slow path |

The 35B workhorse recipe is 32K q8, `-fa on`, `--fit off`, `-ub 1024 -b 4096`,
`-np 1`, `--jinja`.

### 9B micro-batch A/B (2026-11-28)

The 35B-tuned `-ub 1024 -b 4096` was inherited by the 9B alias. A direct
llama-bench A/B on Qwen3.5-9B Q4_K_XL shows the default micro-batch is the
better agent setting because prompt processing dominates:

| Micro-batch / batch | pp512 | tg128 | pp4096 | tg64 after 4K |
|---|---:|---:|---:|---:|
| **512 / 2048 (default)** | 1,627 | 29.18 | **1,911** | **23.40** |
| 1024 / 4096 (35B recipe) | 1,101 | **30.80** | 1,846 | 21.52 |
| 2048 / 4096 | 1,115 | 25.22 | — | — |

At 4K context the default is ~3.5% faster in prefill and ~9% faster in decode.
The 128-token decode figure slightly favors 1024/4096, but the agent workload
is prefill-heavy, so 512/2048 is the recommended 9B setting. This is a
throughput change only; the 9B T100 5/5 result was measured with 1024/4096.

## Qwen4-35B-A3B local test (2026-12-08)

Qwen4-35B-A3B is real (Dec 4, 2026): ~35B main, ~3.8B active, **20.5B
per-layer n-gram embedding (PLE)**, ~2B MTP head, 1M context, Apache-2.0.
The Gemini advice's "3-bit UD-IQ3_XXS on a 16 GB card" does **not** fit:

| Artifact | Weights | PLE table | MTP | Total |
|---|---:|---:|---:|---:|
| UD-IQ2_XXS | 11.06 GiB | 10.73 GiB | 1.47 GiB | 23.26 GiB |
| UD-IQ3_XXS | **16.03 GiB** | 10.73 GiB | 1.47 GiB | 28.23 GiB |
| UD-IQ4_XS | 19.11 GiB | 10.73 GiB | 1.47 GiB | 31.31 GiB |

The RX 9060 XT exposes 16,158 MiB free; the IQ3_XXS **weights alone** are
16.03 GiB, before MTP, KV, or buffers. Only the 2-bit build fits fully, with
the PLE shard mmap/RAM offloaded.

Local runtime: llama.cpp **b13077** Windows ROCm (Qwen4/MTP requires
≥ b12969), RX 9060 XT 16 GB, 32K q8 KV, `--ple` PLE shard, MTP depth 3.

| Case | Decode | Prefill | MTP acceptance |
|---|---:|---:|---:|
| Short prompt (12 tokens) | 72.0 tok/s | 56 tok/s | 57% |
| Real 2,969-token code prompt | **73.9 tok/s** | 783 tok/s | 86% |
| Repetitive 1,800-token code | **119.5 tok/s** | 1,631 tok/s | 100% |
| Real code, MTP off | 59.4 tok/s | 926 tok/s | — |
| Short, MTP off | 56.3 tok/s | 83 tok/s | — |

MTP gives **1.24–1.28×** on realistic prompts and up to ~2× on repetitive
prompts. The 100–120 tok/s figure is the high-acceptance ceiling, not the
general coding speed. The same card's published Strata 4.5-bpw EXL3 Qwen4
result is **61.2 tok/s at 64K / 53 tok/s at 128K**; 100–120+ figures are from
RX 9070 XT-class 16 GB cards (640 GB/s) or 24–32 GB cards.

Quality spot checks on the 2-bit build: T1 **11/11 in 9.2 s**; T3
**6/6 in 39.8 s** at 32K context (an 8K context run failed because the
two-file prompt did not fit). The full 240-file run then resolved **494/494
with zero cleanups** in **5,497.8 s** / **1,937,040 / 75,011 tokens**, full
**1,411** gate; see the T240 comparison table. This is one seed per model, so
it is an efficacy data point, not a reliability distribution.

### Qwen4 prompt/prefill optimization (2026-12-12)

Applied: `-ub 2048 -b 8192`, explicit `-dev ROCm0 -mg 0`, `--fit off`,
`--cache-reuse 256`, client `cache_prompt`, and compact target lists
(current file + “N-file change” instead of all 240 paths).

**Two-file task (T3, 6/6 tests):**

| Setting | Wall | Input | Output |
|---|---:|---:|---:|
| `-ub 1024 -b 4096`, full targets | 39.8 s | 50,273 | 1,317 |
| `-ub 2048 -b 8192` | **24.5 s** | 40,710 | 1,316 |

**20-file task A/B (T20, 90/90 both):**

| Setting | Wall | Input | Output |
|---|---:|---:|---:|
| Baseline: `ub1024`, full targets, no cache | 451.2 s | 144,720 | 9,821 |
| Optimized: `ub2048`, compact targets, cache | 429.1 s | **126,690** | **7,725** |
| **+ targeted tests** | **416.5 s** | 126,690 | 7,725 |
| **+ no plan + `--cache-ram 0`** | 311.5 s | **84,479** | **7,670** |
| **+ async targeted tests** | **278.7 s** | 84,479 | 7,670 |
| + eager PLE (`--lazy-mode off`) | 362.2 s | 84,479 | 7,670 |
| + 2 workers / 2 slots | 436.6 s | 117,618 | 8,154 |
| + 2 workers, deferred tests | 435.6 s | 108,691 | 7,741 |

The two-worker arms are **rejected**: both are slower (~436 s) and lose
quality (88/90, then 84/90 with `datacite`, `scrape.classify`, and
`scrape.compare` missing markers). This is not just test-race overhead;
shared-workspace/model concurrency is a net loss on this PLE/SSD-bound
16 GB configuration. Single-worker + async verification is the verified
ceiling.

Wall **−38%** from baseline with async tests and **−33%** without;
input **−42%**, output **−22%**, quality unchanged (90/90). The async worker
runs the exact targeted test while the next model step is generated; the
mandatory full suite/TDD/end gate still decide quality. The no-plan step
removed 20 plan calls; `--cache-ram 0` alone did not change the in-loop
prefill (~480 tok/s), so the gain is call/token reduction, not PLE residency.
Eager PLE was slower (56.9 s load + no prefill win) and is rejected.
`MTP+ngram-mod` measured **44.5 s** on T3 versus 24.5 s for MTP3, and
`--cache-ram/--ctx-checkpoints` measured 38.8 s, so both were rejected for
this profile.
The 20-file list is small, so most of the gain there is the batch/cache path;
the compact-list gain grows with file count.

**240-file prompt token counts (compact vs full):**

| File | Full | Compact | Saved |
|---|---:|---:|---:|
| `whack26/artifact.py` | 5,739 | 3,730 | 2,009 (35.0%) |
| `whack26/research/pipeline.py` | 5,834 | 3,827 | 2,007 (34.4%) |
| `tests/test_config.py` | 4,971 | 2,959 | 2,012 (40.5%) |

At 239 steps, that is roughly **0.5–1.4M fewer input tokens** depending on
the number of calls per step. The server log shows **no measurable
`cache_n` reuse**; cache entries are allocated and evicted, so the measured
gains are compact prompts, `ub2048`, targeted tests, and skipped plan/index,
not proven prefix-cache hits.

### Remaining engine-bound limits (2026-12-12)

A runtime decomposition of the Qwen4 server found that **77% of prompt-eval
wall is not trunk compute**: steady-state trunk chunks run at ~3,530 tok/s,
but the in-loop rate is 481 tok/s. The default `--cache-ram 8192` evicts the
10.73 GiB PLE page cache, and PLE rows are CPU lazy-reads on a SATA SSD. The
next A/B therefore uses `--cache-ram 0` and optionally `--lazy-mode off`;
`--cache-reuse` is disabled under MTP. The first 240-file fast attempt was
cancelled at 38 min because it used the default cache; no quality result was
recorded from it.

The stock llama.cpp Qwen4 path is now the ceiling for flag tuning:

- Qwen4 prefill: 382–868 tok/s.
- Qwen3.6-35B prefill: ~1,862 tok/s.
- Strata Qwen4 on RX 9060 XT class: ~1,900 tok/s prefill, 53–61 tok/s decode.
- **llama-cpp-rdna-boosts** Windows HIP on the same RX 9060 XT with Qwen4
  IQ2_S: ~1,885 tok/s prefill at 30K, 76–80 tok/s decode, per issue #447.
- QSA sparse-prefill patch: +12% at 33K, +30% at 66K, +46% at 118K (Vulkan
  measurement); the HIP PR is open, not in b13077.

The gap is **not the trunk kernels**: the server's per-chunk timer shows
steady-state trunk prefill at **~3,530 tok/s**, while the in-loop end-to-end
rate is only **481 tok/s**. About **77% of prompt-eval wall is per-request
non-trunk work**, consistent with PLE random-row page faults: 16 rows/token
over a 10.73 GiB table, on a SATA SSD, while the server's default
`--cache-ram 8192` evicts the PLE page cache. The first fix to test is
`--cache-ram 0` (and optionally `--lazy-mode off` / `--load-mode
mmap+mlock`), not another `-ub` value.

`--cache-reuse 256` is **disabled under the MTP context** in this build, and
the server logs show no prompt-token reuse; cache-hit gains are not claimed.
The fork build remains blocked by the missing MSVC/TheRock 10.2 toolchain
(the current b13077 binary is a prebuilt ROCm 10.0 package). IQ2_S is the next
quality candidate; IQ2_XXS is the only quant that currently fits at 32K.

### Qwen4 MTP depth A/B (2026-12-12)

Fixed 2,969-token code prompt, 128 output tokens, same server settings:

| Depth | Wall | Prefill | Decode | Acceptance | Mean len |
|---:|---:|---:|---:|---:|---:|
| 1 | 12.07 s | 296 tok/s | 63.25 tok/s | 0.984 | 1.98 |
| 2 | 10.59 s | 347 tok/s | 63.67 tok/s | 0.977 | 2.95 |
| **3** | **10.14 s** | **358 tok/s** | **68.64 tok/s** | **0.930** | **3.74** |
| 4 | 10.59 s | 343 tok/s | 65.42 tok/s | 0.935 | 4.70 |
| 5 | 13.67 s | 250 tok/s | **71.49 tok/s** | 0.802 | 4.88 |

Depth 3 is the best total; depth 5 is only a decode-number win and loses on
prefill/wall time. The earlier "depth 1/2" question had not been cleanly
tested; it is now, and depth 3 stays in the fast profile.

### Qwen4 top-k expert A/B (2026-12-12)

`--override-kv qwen4exp.expert_used_count=int:N`, same 2,969-token prompt and
server flags:

| Top-k | Wall | Prefill | Decode | Acceptance |
|---:|---:|---:|---:|---:|
| **8** (default) | 10.74 s | 333 tok/s | 70.42 tok/s | 0.930 |
| **6** | **9.51 s** | **377 tok/s** | **78.47 tok/s** | 0.843 |
| 4 | 9.71 s | 361 tok/s | **86.24 tok/s** | 0.959 |

Top-k6 is +11% decode and the best probe wall; top-k4 is a further decode win
but a worse wall. Top-k does **not** free VRAM: all 256 experts stay resident,
so it is a compute-speed knob only, not a PLE-cache enabler.

Quality on T20 with top-k6: **90/90, 310.3 s**, 71,766/13,098 tokens. That is
*slower* than the top-8 async profile (278.7 s) because the run emitted +71%
more output tokens; the faster decode did not translate into a faster task
wall. Single seed, so this is not yet separable from seed variance, but there
is no wall-time evidence to justify top-k6. The profile keeps top-k8.

### Buildchain (2026-12-12)

TheRock 10.2 (`rocm[libraries,devel,device-gfx1200]==10.2.0a20260930`) is
installed into a private venv at `buildchain/rocm-venv`, root
`buildchain/rocm-venv/Lib/site-packages/_rocm_sdk_devel`. CMake 4.5.1 and
Ninja are in `buildchain/tools-venv`; VS 2019 Build Tools (MSVC 19.29)
supplies the CRT/linker/Windows SDK. Source is a clean llama.cpp clone at
`buildchain/llama.cpp-latest` (`a48159c`). No system ROCm, no driver change,
no reboot.

Toolchain facts confirmed on this box:

| Piece | Value |
|---|---|
| clang | AMD clang 24.0.0git, target `x86_64-pc-windows-msvc` |
| HIP | 7.17.26391 (`hipcc.bat --version`) |
| compiler path | `<root>/lib/llvm/bin/clang++.exe` |
| device libs | `<root>/lib/llvm/amdgcn/bitcode` (`ocml.bc` present) |
| required flag | `-Xclang --rocm-device-lib-path=<root>/lib/llvm/amdgcn/bitcode` |

Without the device-lib flag the HIP build dies in `acc.cu.obj` with
`cannot find ROCm device library`. A standalone `-x hip --offload-arch=gfx1200`
probe compiles to a 12,079-byte object with the flag, so the compiler/runtime
pair is functional and the remaining work is llama.cpp CMake wiring, not a
missing SDK.

The build now succeeds and runs on `ROCm0` (16 GB RX 9060 XT) with MTP
acceptance identical to b13077 (0.85849). But the self-built `a48159c` is
**28 % slower at prefill** (220 vs 306 tok/s) and 7 % slower at decode
(68.6 vs 74.0) than the b13077 prebuilt (`9b2d8001a`). The newer tree routes
`LLM_FUSED_OP_FLASH_ATTN_KV_ROWS` to the CPU for two layers because no
HIP/CUDA implementation exists; b13077 does not. A same-toolchain build of
`9b2d8001a` is the decisive check — see `buildchain/BUILD_NOTES.md`.

That check came back negative for the commit theory: `9b2d8001a` built with our
toolchain still ran 189 tok/s prefill. The gap is the **runtime**, not the code.
Combining our clang-24 ggml with the prebuilt's ROCm runtime plus
`GGML_CUDA_FORCE_MMQ=ON` gives:

| Engine | Prefill | Decode |
|---|---:|---:|
| b13077 prebuilt | 306.5 | 74.0 |
| self-built, TheRock runtime only | 189.4 | 72.1 |
| **self-built + b13077 runtime + MMQ** | **387.4** | **90.9** |

+26 % prefill and +23 % decode over the prebuilt, same model, same flags,
identical MTP acceptance (0.85849). T3 was flat (39.1 vs 39.3 s, both 6/6) and
is too small to resolve; T20 is the deciding measurement.

### Correction (2026-12-12): the self-built engine is at parity, not 26 % faster

Interleaved A/B (ours → base → ours → base, 3 reps, single job), paired delta:

| Config | ours | b13077 | paired delta |
|---|---:|---:|---:|
| 35B @ 2,969 prefill | 383.3 | 398.5 | **−3.9 %** |
| 35B @ 2,969 decode | 82.59 | 82.94 | −0.3 % |
| 35B @ 579 prefill | 224.4 | 223.4 | +0.4 % |
| 9B @ 2,969 prefill | 1,175.8 | 1,205.3 | −2.5 % |

The earlier "+26 % prefill / +23 % decode" was **cross-job state drift** — the
b13077 arm had been measured in a different job with a cold page cache. The
Phase 0 30K numbers (ours 398.8 vs base 421.2) already pointed this way; the
2,969 probe was the outlier.

So the honest status of the buildchain is: **it builds, runs and is
comparable — but it is not yet faster.** b13077 stays in production. What the
buildchain buys is the ability to compile and test kernel changes, which is
the prerequisite for any fork work, not a speed win in itself.

A follow-up 3-arm test (base vs bundle vs bundle+MMQ) is running to isolate
whether `GGML_CUDA_FORCE_MMQ` is responsible for the ~4 % deficit.

3-arm result (same job, 3 reps, paired):

| Arm | Prefill | Decode | Wall | vs base |
|---|---:|---:|---:|---:|
| b13077 | 382.6 | 82.83 | 9.37 | — |
| bundle | 398.8 | 82.30 | 9.03 | +4.7 % prefill |
| bundle+MMQ | 401.4 | 84.03 | 8.93 | +5.5 % prefill, +1.5 % decode |

This contradicts the 2-arm run above, which put MMQ at **−3.9 %**. Same
comparison, same interleaving, opposite sign. With a within-job prefill CV of
7.2 % and 3 reps, the standard error on the paired delta is ~4 %, so **all
three engines are statistically indistinguishable** and none of these deltas
is resolvable at this sample size.

Effective noise floor for engine A/B on this box: **±5 % with 3 reps**, which
means a real effect needs either ~15–20 reps or the much steadier
`llama-bench` harness (repeated, `-r 5`). Practical consequence: the fork must
beat stock by more than ~5 % on repeated runs before any of it is
believable.

### T20 end-to-end with the self-built engine (2026-12-12)

| Engine | Wall | Tests | Tokens in/out |
|---|---:|---|---|
| b13077 async (verified) | 278.7 s | 90/90 | 84,479 / 7,670 |
| **bundle-mmq async** | **270.4 s** | **90/90** | **84,479 / 7,670** |

Identical token counts, so the engine is quality-neutral on this path, but the
wall gain is only **3 %**. The reason is context length: the engine's advantage
grows with prompt size.

| Prompt | b13077 prefill | bundle-mmq | Delta |
|---:|---:|---:|---:|
| 635 tok | 157.3 | 174.1 | +11 % |
| 2,969 tok | 306.5 | 387.4 | +26 % |

T20's compact prompts are short, so a 26 % engine win buys ~3 % wall. This is
the empirical case for the QSA sparse-attention work: the payoff is in the
long-context tail, not in short-prompt tasks. See `buildchain/KERNEL_PLAN.md`.

### Model speed matrix (2026-12-12, 2,969-token prompt, 128 out)

| Model | Engine | Prefill | Decode |
|---|---|---:|---:|
| Qwen4-35B-A3B IQ2_XXS | bundle-mmq | 392.7 | 79.1 (MTP) |
| Qwen4-35B-A3B IQ2_XXS | b13077 | 306.5 | 74.0 (MTP) |
| Qwen3.5-9B Q4_K_XL | bundle-mmq | **972.8** | 46.0 |
| Qwen3.5-9B Q4_K_XL | b13077 | **1,113.7** | 45.8 |
| Qwen3.8-27B Q2_K_XL | bundle-mmq | 569.1 | 23.8 |

Two things this settles:

1. **The small dense model is not slower per token — it is 2.5× faster at
   prefill** (973–1,114 vs 393). Its handicap is decode (46 vs 79) and, in the
   harness, token inflation. Break-even for a 3k prompt is ~500 output tokens:
   below that the 9B is ~27 % cheaper per call, above it the 35B wins.
2. **Our engine is model-specific.** `GGML_CUDA_FORCE_MMQ` + the bundled
   runtime is +28 % prefill for the 2-bit MoE but **−13 % for the Q4 dense
   9B** versus b13077. MMQ wins on low-bit expert matmul, rocBLAS wins on Q4.
   Engine choice has to be per model, not global.

### 9B on the same fast profile — T20 (2026-12-12)

Same task, same harness flags, only the model differs:

| Model | Wall | Tokens in | Tokens out | Tests |
|---|---:|---:|---:|---|
| Qwen4-35B-A3B | **278.7 s** | 84,479 | 7,670 | 90/90 |
| Qwen3.5-9B Q4 | 398.2 s | **76,569** | **15,350** | 90/90 |
| Qwen3.5-9B, old full-context harness | 441.3 s | 146,894 | 5,878 | 90/90 |

Two clean conclusions:

1. **The fast profile fixed the 9B's token inflation.** Input tokens fell
   146,894 → 76,569 (−48 %), and are now *below* the 35B's 84,479. The old
   441 s number was largely a harness artefact, as suspected.
2. **The 9B is now decode-bound, not prefill-bound.** It emitted **2× the
   output** (15,350 vs 7,670), and at 46 tok/s that is ~334 s of the 398 s
   wall (~84 %). Decomposition: ~79 s prefill + ~319 s decode.

This corrects the general claim that "prefill dominates the harness": that
holds for the terse 35B (722k in / 50k out at T240) but not for a verbose
model. Wall time depends on the model's output verbosity as much as on engine
speed.

Implication: for the 9B, **decode is the lever**, not prefill. Either
speculative decoding (draft 0.8B, or ngram) or cutting verbosity would matter
far more than any prefill kernel. At 1.7× decode the 9B projects to
~79 + 197 = **276 s**, i.e. parity with the 35B.

### MTP is not per-call overhead (2026-12-12)

Hypothesis: MTP draft-context setup costs ~1.5 s per request, making it a wash
on short calls. Measured, it is false:

| Prompt | MTP | Prefill | Decode | Wall |
|---:|---|---:|---:|---:|
| 579 | on | 179.4 | **71.6** | **5.0 s** |
| 579 | off | 208.9 | 52.8 | 5.2 s |
| 2,969 | on | 356.4 | **73.5** | **10.1 s** |
| 2,969 | off | 350.5 | 53.0 | 10.9 s |

MTP costs ~14 % prefill at 579 tokens, nothing at 2,969, and buys **+36–39 %
decode**. It is a net win at both sizes. The per-call-overhead theory is dead.

### Measurement caveat: ±20–30 % variance at short prompts

The same config (579 tokens, MTP on) produced 145.3 tok/s prefill in one run and
179.4 in another, and 96.3 vs 71.6 decode. Short-prompt numbers are not
repeatable enough for single-sample conclusions, which also makes the
"~2.7 s fixed cost per call" fit unreliable. Any further claim needs repeated
runs or larger prompts.

### Where the kernel question stands after Phase 0

| Hypothesis | Verdict |
|---|---|
| Attention dominates prefill | **rejected** — prefill flat 8K→30K |
| PLE paging dominates | **rejected** — eager vs lazy identical |
| MTP setup overhead | **rejected** — MTP is net positive |
| MoE marginal prefill slow | **survives** — ~460 vs ~1,500 tok/s for dense |

What remains is a single real kernel gap: the MoE matmul path (`MUL_MAT_ID`,
256 experts, IQ2_XXS) runs at roughly a third of a dense model's marginal rate.
That is the fork's territory, not a small local patch, and it is worth ~2–3×
on prefill if it can be recovered.

### Ubatch cliff: `-ub 2048` costs 2.1× (confirmed, 2026-12-12)

Same build, same prompt (2,969 tokens), three fresh-server repeats each:

| `-ub` | Prefill | CV | Decode | Wall |
|---:|---:|---:|---:|---:|
| 128 | 743.2 | 0.5 % | 59.5 | 5.1 s |
| **256** | **828.1** | 3.2 % | 59.1 | **4.7 s** |
| 512 | 428.4 | 2.1 % | 57.6 | 8.0 s |
| 1,024 | 394.4 | 0.7 % | 57.3 | 8.7 s |

There is a **cliff between 256 and 512**: prefill nearly halves, and it keeps
degrading to 353 tok/s at 2,048. The production profile uses `-ub 2048`, i.e.
the worst of the four. At `-ub 256` per-token prefill cost is 1.21 ms instead
of 2.9 ms.

This is the first speed finding in the session that clears the noise floor by
a wide margin (2.1× against a ±5 % floor), and it needs no kernel work.
Mechanism is still unknown — most likely a slow path or workspace/allocation
blow-up in the MoE matmul once the expert batch crosses ~512 tokens.

Not yet validated: behaviour at 30K tokens, and end-to-end harness wall plus
the 494/494 + 1,411 gate. Do not change the production profile until both are
done.

### The cliff gets worse with context: 3.6× at 30K (2026-12-12)

29,284-token prompt, same build:

| `-ub` | Prefill | Wall | Decode |
|---:|---:|---:|---:|
| **256** | **1,308.2** | **23.0 s** | 50.8 |
| 512 | 479.5 | 61.8 s | 45.9 |
| 2,048 | 361.6 | 81.8 s | 39.6 |

At long context the gap is **3.6×**, not 2.1×: 23 s versus 82 s for the same
prefill. Decode improves too (50.8 vs 39.6). Throughput also rises with prompt
length at `-ub 256` (828 tok/s at 2,969 → 1,308 at 29,284), so the fixed-cost
component is being amortised rather than the marginal rate degrading.

Implication for the suite: T240 spends ~722k input tokens. At 362 tok/s that
is ~2,000 s of prefill; at 1,308 it is ~550 s. The 2,088 s profile could fall
substantially if this survives the quality gate.

Also worth noting: 1,308 tok/s at 30K is in the same range as the fork's
claimed ~1,884. Much of the fork's apparent advantage may be this batching
effect rather than exotic kernels.

Validation in flight: 2×2 MTP × ubatch at 3K, then T20 with `-ub 256`, then a
240-file seed if T20 stays green.

### MTP and small ubatch compound (2026-12-12)

2×2 at 2,969 tokens, two reps each (the ub-2048/no-spec arm failed to load — a
typo in my config file, not a real result):

| Arm | Prefill | Decode | Wall |
|---|---:|---:|---:|
| `-ub 256` + MTP | 810.3 | **99.5** | **5.0 s** |
| `-ub 256`, no MTP | 851.2 | 59.5 | 5.6 s |
| `-ub 2048` + MTP (production) | 356.5 | 70.3 | 10.2 s |

MTP is worth far more at small ubatch (+67 % decode: 59.5 → 99.5) than at
2,048 (+25 %), and it costs only ~5 % prefill. The production configuration
(`-ub 2048` + MTP) is the worst of the three by a factor of **2× in wall time**
on the same prompt.

Best known configuration: `-ub 256` + MTP → **810 prefill / 99.5 decode /
5.0 s** versus production's 356 / 70 / 10.2 s.

### T240 with `-ub 256`: 1,064 s, 494/494 (2026-12-12)

| Profile | Wall | Tests | Tokens in / out |
|---|---:|---|---|
| `-ub 2048` (verified) | 2,088.0 s | 494/494 | 722,263 / 50,442 |
| **`-ub 256`** | **1,064.0 s** | **494/494** | 714,876 / 46,937 |

**1.96× faster**, same 494/494, and slightly fewer tokens (input −1 %, output
−7 %). The speedup matches the T20 ratio (1.90×) almost exactly, so the effect
is stable across task sizes rather than a small-task artefact.

This is the first configuration change in the session that is both large and
survives the full task suite. It beat every engine, kernel and PLE result by an
order of magnitude, and it required no compilation.

Remaining gate: the 1,411-test full suite on this workspace
(`results/full_suite_t240_ub256.txt`).

**Gate passed:** 1,351 + 34 + 20 + 6 = **1,411 passed**, 10 skipped,
6 xfailed, all sections exit 0. So `-ub 256` is verified on both axes —
494/494 on the task suite and 1,411/1,411 on the full repo suite — and it is
now the production ubatch (`qwen4_task.py`, `qwen4_t240.py`,
`agent/tasks/t240_semantic_fast/profile.json`).

### T20 with `-ub 256`: 146.5 s, 90/90 (2026-12-12)

Same engine, same flags, only the ubatch changed:

| Profile | Wall | Tests | Tokens in / out |
|---|---:|---|---|
| `-ub 2048` (verified production) | 278.7 s | 90/90 | 84,479 / 7,670 |
| **`-ub 256`** | **146.5 s** | **90/90** | 79,951 / 7,084 |

**1.90× faster end-to-end (−47 %)**, same test count, slightly fewer tokens.
This is the first change in the session that survives from microbenchmark to
the real harness, and it is larger than every engine/kernel result combined.

Still required before adoption: a full 240-file seed with 494/494,
0 cleanups/fallbacks, the 1,411 gate, and a wall time under 2,088 s.

### Why 1,308 vs 810 tok/s: different prompt lengths

Both numbers are correct and measure different points on the same curve.
Prefill throughput rises with prompt size because per-eval costs amortise:

| Prompt | Prefill |
|---:|---:|
| 2,969 | 810 (with MTP) / 851 (no MTP) |
| 29,284 | 1,308 (no MTP) |

Like-for-like (no MTP) that is 851 → 1,308 from 3K to 29K. The gap is a
size effect, not a regression.

### The cliff is MoE-specific (2026-12-12)

Dense 9B, `llama-bench`, pp512:

| `-ub` | pp512 | tg64 |
|---:|---:|---:|
| 256 | 2,161.3 | 47.8 |
| 512 | 2,240.2 | 47.7 |
| 2,048 | 2,247.2 | 47.9 |

**Flat.** The dense model is unaffected by ubatch, so the 2–3.6× penalty belongs
to the MoE path (`MUL_MAT_ID`, 256 experts, IQ2_XXS), not to batching in
general. That also means `-ub 256` is not a universal recommendation; it is
specific to this model family.

### There is no per-request overhead (2026-12-12)

Client wall time vs server-reported model time (prompt eval + eval), Qwen4:

| Prompt | wall | model | overhead | prefill |
|---:|---:|---:|---:|---:|
| 114 | 2.90 | 2.91 | −0.02 | 43 (first request, cold) |
| 579 | 0.91 | 0.91 | 0.00 | 783 |
| 1,061 | 1.17 | 1.17 | 0.00 | 1,097 |
| 2,062 | 1.73 | 1.72 | +0.01 | 1,340 |
| 2,969 | 2.27 | 2.28 | −0.01 | 1,415 |

Client and server agree to ±0.02 s, so **request overhead is ~0**: template
rendering, tokenisation, slot setup and graph allocation are all negligible.

The "~1.4 s fixed cost per call" reported earlier was an artefact of fitting a
straight line across two different throughput regimes. What actually exists is
a **throughput ramp with prompt size** — 43 tok/s on the first cold request,
783 at 579 tokens, 1,415 at 2,969 — because per-eval work is amortised over
more tokens. There is no per-request tax to optimise away.

At `-ub 256` the 2,969-token point is **1,415 tok/s**, against 471 for
`-ub 2048`: a full 3× on prefill.

### Quant ladder: IQ2_S rejected (2026-12-12)

Same corpus (256 KB `whack-26` code, 32 × 4,096-token chunks, `-ub 256`):

| Model | PPL | vs XXS |
|---|---:|---:|
| UD-IQ2_XXS | 1.6653 ± 0.0133 | — |
| UD-IQ2_S | 1.6505 ± 0.0131 | **−0.9 %** |

The difference is inside the ±1.3 % error band — no measurable quality gain.
And it is slower, not just neutral:

| top-k | IQ2_S prefill | IQ2_S decode | IQ2_XXS prefill | IQ2_XXS decode |
|---:|---:|---:|---:|---:|
| 8 | 286.0 | 61.0 | 788.5 | 57.2 |
| 6 | 361.2 | 65.2 | 888.3 | 59.2 |
| 4 | 396.8 | 67.5 | 925.2 | 61.5 |

Prefill is **2–2.7× slower** for a statistically invisible PPL change. IQ2_S
stays off; IQ2_M was never downloaded and is now moot. The quant question is
closed at IQ2_XXS, and the top-k hierarchy (k8 < k6 < k4 in both models) again
matches the ~22 % expert share.

### QSA enablement (2026-12-12) — mechanism identified, verdict pending

Qwen4's QSA is **not** the `kv_rows` path. `qwen4exp.cpp:1011` passes the
selection as the attention **mask** and its length as `n_kv_max`:

```c
build_attn_mha(q, k, v, sel, nullptr, ..., n_sel, kq_scale, il);
                          ^mask  ^kv_rows = nullptr
```

Instrumentation (one-shot `fprintf`, because llama-library INFO logs are
filtered in server mode) confirms both mechanisms at once:

```
build_attn_inp_attn_mask: QSA_DIAG fused_kv_rows=1 kv_unified=1 n_kv_rows=65536 n_kv=65536
build_attn_mha:           QSA_DIAG kv_rows=0        n_kv_max=2051  n_kv=65536
```

`n_kv_rows == n_kv` (whole cache) is the SWA cell-list feature; the QSA
selection is `n_kv_max = 2051` (2,048 cells + padding) on the sparse path.

Gates found and widened (all in `buildchain/llama.cpp-9b2`):

| Change | Effect |
|---|---|
| `kv_rows` selector: AMD → `BEST_FATTN_KERNEL_TILE` | 19/19 backend `kv_rows` cases now pass on gfx1200 (CPU reference) |
| `tile_shall_use_sparse`: `IS_GCN` → `IS_AMD` | sparse path reachable on RDNA at all |
| RDNA guard: `Q->ne[1] != 1 → dense` | sparse is 1 query/block; prefill must stay dense |

Also established while chasing this: **f16 KV is 2.4× faster than q8 at 57K**
(951.3 vs 390.2 prefill, 49.66 vs 28.43 decode) — the original "QSA win" was
entirely f16. At 3K the ranking reverses (q8 220.3 vs f16 178.6), so q8 stays
correct for the 32K production profile and f16 is the long-context choice.

Status: sparse decode at 57K runs far slower than dense (in flight), so the
verdict is pending. Correctness of the sparse path via `test-backend-ops` and
T20 90/90 are still required before any claim that QSA "works".

### Prompt-overlap restructure and `-b 512` (2026-12-12)

**Overlap, measured on a live T20 dump** (24 calls, 326,477 chars ≈ 81,619 tok):

| Ordering | Reusable chars | Share | ~Tok | Prefill saved |
|---|---:|---:|---:|---:|
| legacy | 38,333 | 12.3 % | 9,583 | 6.8 s |
| stable_first | 40,518 | 13.0 % | 10,130 | 7.2 s |
| **content_last** | **56,060** | **17.9 %** | **14,015** | **10.0 s** |

The debug trace showed why pure reordering was initially a no-op: the file
name was embedded in the `TARGET FILES` line, so every *new file* invalidated
the prefix at 1,387 chars. Splitting it (`TARGET FILES: N-file change` stable,
`CURRENT FILE: <rel>` separate) plus `content_last` (failure text last) is the
restructure; `AGENT_PROMPT_ORDER` selects `legacy|stable_first|content_last`.

**Live verdict (legacy vs content_last), and it contradicts the simulation:**

| Ordering | Requests | Sent | Processed | Reused | Reuse % |
|---|---:|---:|---:|---:|---:|
| legacy | 24 | 80,546 | **65,066** | 15,480 | 19.2 % |
| content_last | 23 | 77,908 | **64,906** | 13,002 | 16.7 % |

Per request: 2,711 (legacy) vs 2,822 (content_last). So **the restructure does
not improve real reuse** — the `analyze_orders.py` prediction (12.3 % → 17.9 %)
was a character-level LCP over a fixed request set, and it over-predicted:
actual reuse is dominated by default single-slot matching and same-file retry
patterns, not by block ordering.

Practical conclusion: the prompt restructure is **cosmetic** (cleaner prompt,
file name no longer embedded in the target line) but yields no measurable
token or wall saving on this workload. Keep it for clarity, do not claim a
gain. The overlap tool remains useful for designing *new* workloads (test-dev,
planner) where a genuinely shared multi-thousand-token prefix exists.

| Arm | `cache_prompt` | `--cache-ram` | Processed | Prefill | Other | Wall |
|---|---|---:|---:|---:|---:|---:|
| A | 0 | 0 | **64,906** | 56.6 s | 16.1 s | 153.4 s |
| B | 1 | 2048 | **64,906** | 53.7 s | 16.6 s | 149.7 s |

So the 13,002-token reuse is **default single-slot prefix reuse**, not a result
of the flags: `cache_prompt` and `--cache-ram` are neutral here (Δwall 3.7 s is
run noise), and there is **no decode regression** (aggregate 94.1 vs 94.0
tok/s; the "103 tok/s" baseline earlier was a per-request figure, not the
aggregate). The restructure's own effect is therefore isolated by running the
**legacy** order with identical flags and comparing processed tokens against
64,906 — running now.

**Dense GEMM — one improvement, verified:**

| Arm | Prefill | Decode |
|---|---:|---:|
| 3K, `-b 512` | 784.2 | **107.3** |
| 3K, `-b 8192` | 805.0 | 101.4 |
| 29K, `-b 512` | 1,208.3 | **81.9** |
| 29K, `-b 8192` | 1,214.4 | 71.8 |

Decode **+5.8 % at 3K, +14 % at 29K** (3 reps, CV ≤1 %); prefill −2.6 % at 3K,
flat at 29K. Adopted for the **long-context profile** (decode-bound); the
production 32K profile stays at `-b 8192` (prefill-bound). T240 validation with
`-b 512` and the 1,411 gate are pending.

### Ubatch cliff attributed: it is a `-ub` / `-b` interaction (2026-12-12)

The 2.3× "ubatch cliff" (`-ub 512` at 428 tok/s vs `-ub 256` at 828) is **not**
a kernel property. Three independent measurements:

| Test | Result | Conclusion |
|---|---|---|
| 9B dense, `llama-bench` pp512 at ub 256/512/2048 | 2,161 / 2,240 / 2,247 tok/s | dense GEMM has **no** ubatch cliff |
| Qwen4, top-k 8 vs 1 at `-b 512` | ub256 777.9→955.9, ub512 824.9→971.7 | no cliff, and **ub 512 is 6 % faster** |
| Qwen4, `-ub 512` with `-b 8192` | 428 tok/s | the cliff only appears when `b ≫ ub` |

So the earlier "ub 256 is optimal" was conditional on `-b 8192`. With matched
batching, **`-ub 512 -b 512`** is the fastest prefill configuration measured
(824.9 vs 777.9 for ub 256/b 512). Harness validation of that pairing is
running (`t20-ub512-b512`), against the current best T20 of 134.8 s.

This does not create new headroom in the matmul itself: prefill still sits at
~8.5 TFLOPS effective (~19 % of peak), and every configuration knob tried
(`-ub`, `-b`, MMQ vs rocBLAS, threads, compute type) moves it by ≤6 %. What it
does establish is that the plateau is **not** caused by a bad tile choice that
a flag could fix. That was later strengthened by kernel work and a dispatch
trace — see *Dense-GEMM kernel work* below: the expert GEMM is only 18 % of
prefill and its tiles are pinned to J≈16 by MoE dispatch, so the earlier
"kernel work untested" caveat is now resolved in favour of the stronger claim.

### `-b 512` end-to-end: rejected on T240 (2026-12-12)

| Config | Wall | Tests | Tokens in / out | Decode implied |
|---|---:|---|---|---:|
| `-b 8192` (production) | **1,064.0 s** | 494/494 | 714,876 / 46,937 | ~101 tok/s |
| `-b 512` | 1,145.4 s | 494/494 | 712,381 / **55,185** | ~100 tok/s |

The microbenchmark gain (+5.8 % decode at 3K, +14 % at 29K) does **not**
survive the harness: prefill is unchanged (712k tokens either way) and the
implied decode rate is ~100 tok/s in both. The 81 s wall difference is entirely
the model emitting **17.6 % more output tokens** in that run (55,185 vs 46,937),
i.e. run-to-run verbosity, not engine speed.

**Decision: reject `-b 512` for the production 32K profile.** Keep `-b 8192`.
The `-b 512` measurement stands as a microbenchmark result, but it does not
translate into task wall time, so it is not adopted anywhere. The 1,411 gate on
this workspace passed anyway, confirming the configuration is quality-safe:

```
main:         1351 passed, 10 skipped, 60 deselected, 6 xfailed  (201.2 s)
scrape_fetch:   34 passed
security:       20 passed
config:          6 passed
                ───────────
                1,411 passed   (results/full_suite_t240_b512.txt)
```

### Dense-GEMM kernel work: the retuned tile is never executed (2026-12-12)

First kernel-level experiment, not a flag: the IQ2_XXS `J=128` entry in
`mmq-config-rdna4.cuh` (gfx1200, non-fallback) was changed from

```c
CASE(GGML_TYPE_IQ2_XXS, 256, 2, 128, 128, ...);   // 256 threads, 128 rows/tile
CASE(GGML_TYPE_IQ2_XXS, 128, 2,  64, 128, ...);   // 128 threads,  64 rows/tile
```

incremental rebuild of `ggml-hip` (`BUILD_OK`), bundled separately, and run
**interleaved** against the unmodified build (3 reps each, ub 256 / b 8192,
2,969-token prompt):

| Arm | Prefill tok/s | Decode tok/s | Paired delta |
|---|---:|---:|---|
| base | 795.5 | 57.87 | — |
| retune | 801.0 | 58.23 | **+0.7 % / +0.7 %** |

That is inside the ±5 % noise floor. The reason it is noise turned out to be
worth more than the experiment: a host-side trace of
`ggml_cuda_mmq_get_config` (temporary wrapper printing every distinct
`(type, J, fallback)` actually dispatched, reverted afterwards) shows which
tiles the model really runs:

| ub | Tiles dispatched for the expert quants (IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S) |
|---:|---|
| **256 (production)** | **J = 8, 16 only** |
| 2048 | J = 8, 16, 24, 32, 40, 48, 56, 64 |

The `J=128` expert entry **is never selected at any ubatch we run**, so the
retune edited a code path that does not execute. Dense-layer types (`Q4_K`,
`Q6_K`, `Q8_0`) do reach `J=128`, but they are the smaller FLOP share.

Cause: expert matmuls go through grouped `mul_mat_id`, whose per-expert row
count is ≈ `ub × topk / n_experts` = 256 × 8 / 128 = **16 rows**. MoE dispatch,
not the ubatch flag, pins the expert GEMM tile to `J≈16`.

### Second attempt, on the tile that is actually used (still null)

Since the trace identified the live tile, the same experiment was repeated on
it — IQ2_XXS `J=16`, non-fallback, `occupancy 2 → 4`. `occupancy` feeds
`__launch_bounds__` in `mmq.cuh:1023`, so this is a real register-allocation /
resident-block change, not a no-op edit; the build recompiled `mmq.cu` and
relinked. Interleaved A/B, 3 reps, ub 256 / b 8192, 7,396-token prompt:

| Arm | Prefill tok/s | Decode tok/s | Paired delta |
|---|---:|---:|---|
| base | 1,122.7 | 57.18 | — |
| occ4 on J=16 | 1,123.7 | 57.53 | **+0.1 % / +0.7 %** |

Null, exactly as the 18 % ceiling predicts (a 50 % faster expert kernel would
be worth ~9 % prefill, ~3.5 % of task wall — under the noise floor).

Both experiments were reverted (`mmq-config-rdna4.cuh.bak`, `.bak2`) and the
tree rebuilt clean (`BUILD_OK`, no `TILE_RETUNE`/`HOT_OCC4`/`MMQ_TRACE` left).

### How much of prefill is expert GEMM at all: top-k decomposition

Prefill tok/s, ub 256 / b 8192, 2,969-token prompt, 2 reps:

| expert_used_count | Prefill tok/s (mean, sd) | ms/token |
|---:|---|---:|
| 8 (production) | 845.8 (7.4) | 1.182 |
| 4 | 931.5 (2.6) | 1.074 |
| 2 | 993.1 (29.4) | 1.007 |

Fitting `t = a + b·k` gives `a = 0.965 ms`, `b = 0.0271 ms` per expert, so at
k = 8 the expert GEMMs occupy **18.4 % of prefill** and 81.6 % is attention,
dense layers and everything else.

**This is the ceiling.** Even a hypothetical *zero-cost* expert GEMM would cut
prefill by ≤18 %, and an 18 % prefill cut is at most ~7 % of T20 model time
(prefill 56.6 s of 137.3 s), which is the size of delta the harness has already
dissolved three times over (`-b 512`, `ub512/b512`, `--cache-ram`). So no amount
of tile retuning, WMMA matmul, epilogue fusion or split-K in the expert path can
show up in task wall time. The claim is now stronger than "no configuration
knob remains": **no dense/expert GEMM optimization can matter here**, because
the optimizable part is 18 % of prefill and 18 % of prefill is ~7 % of the task.

Corollary: `expert_used_count=4` buys +10 % prefill, but that changes the model,
and it was already rejected on output length. The only lever with real headroom
is reducing the *number* of expert GEMMs or their precision — not making each
one faster.

### Routing vs inside-the-expert (asked 2026-12-12)

Model metadata: 41 layers, hidden 2048, 256 experts, 8 used, expert FFN 512.

| Per token | Arithmetic | Traffic | Share of prefill |
|---|---:|---:|---:|
| routing (gate 2048→256, top-8 over 256, gather/scatter 8×2048) | 43 MFLOP | ~128 KB | ~0.3–0.5 % |
| expert matmuls (8 experts × 3 mats × 2048×512 × 41 layers) | 2.06 GFLOP | ~810 KB | **18.4 %** (measured) |
| attention + dense + shared expert + norms/head | — | — | ~81 % |

Routing is ~48× less arithmetic and ~6× less memory than the expert matmuls; on
the 1.18 ms/token prefill budget it needs only a few µs. Inside the expert is
where the time goes, and even that is only 18 % — the prefill floor is
attention/dense/launch overhead, not MoE bookkeeping.

Sanity check on the small-tile regime: `expert_used_count=1` does **not** speed
prefill up (805 ± 123 tok/s vs 846 ± 7 at k=8, 2 reps) even though expert FLOPs
fall 8×. At one row per expert the grouped GEMM is utilisation-bound, so cutting
experts further buys nothing; the measured linear slope only holds over k=2…8.

For completeness, larger ubatch does not push expert tiles into the efficient
regime, it just loses severity: on the same 7,396-token prompt, ub 256 gives
1,122.0 tok/s and ub 2048 gives 373.8 tok/s (1 rep each, healthy bundle).

Measurement note: the same binary run from the *build* directory
(`build-hip-9b2-mmq\bin\`) is 2.2× slower on prefill (380 vs 858 tok/s) because
that directory lacks the ROCm/rocBLAS runtime DLLs and kernel sets that the
bundle carries. All timing above is from bundles; a raw `bin\` run is a
degraded runtime and must never be used for a timing claim.

### Can the isolated winners be combined? (2026-12-12)

Short answer: the production profile **already is** the combination of every
lever that wins at the sizes this harness actually runs, and each remaining
"isolated win" fails when stacked.

What the harness actually sends: the T240 server log has **240 requests, mean
2,846 prompt tokens, median 2,834, p99 4,926, max 5,234**. So every lever that
only pays off past ~30K is irrelevant here.

| Lever (isolated best) | Stacked result | Verdict |
|---|---|---|
| `-b 512` (decode +5.8 % @3K, +14 % @29K) | with `-ub 256`: T20 144.6 s vs 134.8, T240 1,145.4 s vs 1,064.0 | loses |
| `-ub 512` (824.9 vs 777.9 tok/s @b512) | `ub512/b512`: T20 145.8 s, flat; at `b 8192` it is the 428 tok/s cliff | loses |
| f16 KV (951 vs 390 tok/s @57K) | at production sizes: 2.8K 580 (q8) vs 605 (f16), then reversed order 791 vs 651 → **sign flips**, i.e. noise; 5.2K 990 vs 962 (q8 wins both orders) | only >32K |
| `expert_used_count=6` (377 prefill / 78 decode) | T20 310.3 s vs 278.7 (emitted +71 % output) | loses |
| MTP depth 5 (71.5 decode) | depth 3 is the wall/prefill optimum (12.07/10.59/**10.14**/10.59/13.67 s) | already at optimum |
| `--cache-reuse 256` | disabled under the MTP context in this build | unavailable |
| `--cache-ram 4096` | T20 neutral (default slot reuse already applies); only pays for repeated >32K prefixes (139 s → 1.7 s) | situational |
| eager PLE (`--lazy-mode off`) | T20 362.2 s vs 278.7 s (56.9 s load, no prefill win) | loses |
| 2 slots / 2 workers | 436.6 s, 86/90 | loses |

So "combining" is a choice of bundle by prompt length, not a stack:

- **≤32K (production):** `-ub 256 -b 8192 -ctk q8_0 -ctv q8_0 -c 32768 -np 1`
  + MTP-3 → 1,064 s T240 / 134.8 s T20.
- **>32K (planner):** `-ub 256 -b 512 -ctk f16 -ctv f16 --cache-ram 4096`
  + MTP-3 → 951 vs 390 tok/s at 57K.

Measurement caveat from this sweep: the same config measured 580 tok/s in one
job and 791 in the next. Only *within-job* comparisons are valid, and the
2.8K f16 "win" appeared in one order and reversed in the other — recorded as
noise rather than a result.

### QSA on RDNA: the kernel was trapping, not slow (2026-12-12)

The earlier "QSA is non-viable on gfx1200" verdict was produced by a **kernel
trap**, not by the algorithm. `fattn-tile.cuh` had:

```c
#ifndef GCN
    if constexpr (use_sparse) { NO_DEVICE_CODE; return; }   // prints, then __trap()
#endif
```

So every sparse attention launch died with
`HIP kernel flash_attn_tile has no device code compatible with HIP arch 1300`
16,365 times in one 57K run, which is why that run took an hour. The sparse
tile kernel is a plain row gather (`rows[k]`); nothing GCN-specific. Building it
for RDNA too (`#ifndef GCN` guard removed) gives:

- **Correctness:** `test-backend-ops test -o FLASH_ATTN_EXT -b ROCm0 -p n_kv_max=2048`
  → **25/25 passed**, including the QSA shape `hsk=256, nh=2, n_kv_max=2048` at
  kv 4096/8192/16384/32768 and q8_0/q4_0 KV variants.
- **Speed at 50K** (same prompt, same flags, interleaved arms):

| Arm | Prefill | Decode |
|---|---:|---:|
| dense | 851 / 967 tok/s | 16.9 / 18.5 tok/s |
| **QSA sparse** | 960 tok/s | **51.6 / 51.8 tok/s** |

  That is **≈2.9× decode** at 51K with identical output text. At 44K it is
  2.4× (47.7 vs 19.5). Prefill is unchanged because the guard forces dense for
  `Q->ne[1] != 1`.
- Also added `GGML_QSA_DENSE=1` as a same-binary dense switch so quality A/B is
  not confounded by build differences.

### Recall and parity: QSA == dense when the window is right (2026-12-12)

`tools/qsa_recall.py`: code-filled context with six `PROJECT=<code>` needles at
fixed depths, asked for in one answer; 256 output tokens (96 truncated the
answers and made the scores noise); scored tolerantly (code within ±120 chars
of the name). Dense arm = same binary with `GGML_QSA_DENSE=1`.

| Prompt tokens | dense | QSA (no window) | QSA `QSA_LOCAL=1024` | decode dense -> QSA |
|---:|---|---|---|---:|
| 16,085 | 6/6 | 6/6 | **6/6** | 55.8 -> 58.2 |
| 44,059 | 6/6 | 6/6 | **6/6** | 19.4 -> 45.9 (2.4x) |
| 51,389 | **0/6** | 0/6 | - | 17.5 -> 48.4 |
| 98,848 | **6/6** | **0/6** (degenerate) | **6/6, twice** | 10.7 -> 48.0 (4.5x) |

Two corrections to the earlier write-up, both measured on one build:

1. **51K is not a QSA failure.** Dense fails the same task identically at
   51,389 tokens (continues the document). Repeated twice. The earlier "dense
   6/6 at 51K" came from a different build/session and does not reproduce, so
   51K is a model/prompt effect and is excluded from the comparison.
2. **The sparse path is numerically exact, at every length.** First-decode-step
   logprobs (`tools/qsa_logits.py`, temperature 0, top-8 logprobs) are
   **bit-identical** between dense and QSA at 5,031 / 44,059 / 47,487 / 51,389 /
   98,848 tokens: `max_abs_dlogp = 0.0`, same top-1 id and value.

So the defect is **multi-step**, not per-step: at 98,848 tokens QSA degenerates
after the first tokens (repeats `</s>` or chat-template markup) while dense
answers 6/6. A guaranteed recent window fixes it, and the window size matters:

### Window vs length and task: the band was task-specific (2026-12-12, corrected)

Same binary, same tolerance scoring, 2 reps per arm, needles planted at fixed
depths. Two lengths and two task widths:

| length | task | dense | QSA W=0 | QSA W=512 | QSA W=1024 | QSA W=1536 | QSA W=2048 |
|---:|---|---|---|---|---|---|---|
| 16,085 | 6 facts | 6/6 | 6/6 | - | 6/6 | - | - |
| 44,059 | 6 facts | 6/6 | 6/6 | - | 6/6 | - | - |
| **70,159** | **8 facts** | **8/8, 8/8** | **8/8, 8/8** | **8/8, 8/8** | **8/8, 8/8** | **8/8, 8/8** | **8/8, 8/8** |
| 98,848 | 6 facts | 6/6 | 0/6, 0/6 | 0/6, 0/6 | 6/6, 6/6 | 6/6 | 0/6, 0/6 |
| **98,893** | **8 facts** | **0/8, 0/8** | **0/8, 0/8** | - | **0/8, 0/8** | - | - |
| 100,188 | repo QA | 3/3, 3/3 | - | - | 3/3, 3/3 | - | - |

Three corrections follow from this table:

1. **The window is not needed at 70K at all.** Every value — including W=0, no
   window — scores 8/8, twice. The visible-set "band" measured at 99K does not
   exist at 70K.
2. **The 99K failures are mostly the model, not QSA.** On the 8-fact task at
   98,893 tokens the *dense* arm also scores 0/8, twice, with the same
   document-continuation output. QSA cannot be blamed for a task the baseline
   fails.
3. **The one real QSA-vs-dense gap is the 6-fact task at 99K:** dense 6/6 while
   QSA W=0 is 0/6, and W in 640…1536 restores 6/6. That is where the window
   earns its place — a near-limit safety net, not a general requirement.

**Reproduction failure (same day, after the diagnostics were stripped):** the
6-fact / 99K case that passed 6/6 twice at W=1024 later returned **0/6 with the
same setting** on the cleaned build (degenerate `</user>` repetition), while the
auto rule correctly selected W=1024 (`QSA_LOCAL auto: n_kv=131072 -> 1024`).
So the 99K needle outcome is **not reproducible across builds** and the window
is not a reliable stabiliser at that length; it can help, but it cannot be
claimed as a fix. What remains solid is the comparison where the baseline
itself works: at 70K every window (including none) matches dense 8/8, and the
repo-QA task at 100K matches dense 3/3 with and without the window.

So the operating rule is length-relative, not a fixed constant:

```
W = (n_kv >= 80,000 cells) ? 1024 : 0
```

- **≤ 70K: W = 0.** Measured 8/8 with no window, so there is no reason to pay
  the +1024 gathered rows.
- **≥ 99K: W = 1024** as a safety net. It passed the 6-fact task twice and then
  failed once on a later build, so this is a heuristic, not a proven fix.
- The 70K→99K crossover is *not* measured (80,000 is the midpoint of 70,159-good
  and 98,893-fragile), and W=1024 at 70K also passes, so a fixed 1024 is a safe
  but slightly wasteful fallback if the length is unknown.
- The old "band is 2,533–3,284 visible cells" claim is withdrawn: the same
  2,050 cells pass at 70K and fail at 99K on the 6-fact task, so neither cell
  count nor context fraction explains the outcome; the pass/fail boundary moves
  with both length and task.

### The 99K QSA gap: mechanism, not a window constant (2026-12-12)

The 6-fact / 99K case separates the arms reproducibly on the clean binary:

| arm | rep 0 | rep 1 | rep 2 | decode |
|---|---|---|---|---|
| dense | 6/6 | 6/6 | 6/6 | 11.0–11.3 tok/s |
| **QSA (W=0)** | **0/6** | **0/6** | **0/6** | 49.5–49.7 tok/s |

Per-token capture (`tools/qsa_logits.py`, `LOGITS_NPREDICT=24`, same prompt,
temperature 0) localises it exactly:

| step | dense | QSA |
|---:|---|---|
| 0–4 | `</` `user` `>` `\n\n` `</` | identical tokens; step-1 logprobs bit-identical (`max_abs_dlogp = 0.0`) |
| **5** | **`document`** (logprob −1.4471) | **`assistant`** (logprob −1.4413) |
| 6+ | `>` `\n\n` `Assistant` `:` … then `ORION=4817` … | `>` `\n\n` `</` `turn` `>` … repeating template tags |

So the failure is **not** a missing instruction at the query step (step 1 is
bit-identical) and **not** a gross selection error: over the first five tokens
the sparse attention's slightly different output flips a genuine near-tie
(`document` vs `assistant`, Δlogp ≈ 0.006 between the two candidates), and the
`assistant` branch leads into a chat-template repetition attractor from which
the model never starts answering. The local window helps only insofar as it
perturbs that tie in the right direction — which is why W=1024 fixed it twice
and then failed once: it is breaking a coin-flip, not enforcing a mechanism.

This reframes the quality gap: QSA matches dense wherever the continuation is
not sitting on a template near-tie (70K 8/8 with no window, repo-QA 3/3 at
100K), and loses when it is. The obvious follow-up is a **dense warm-up**: run
the first D decode steps with full attention (cost at 99K: D × ~88 ms; D=8 is
0.7 s, under 0.5 % of the 162 s prefill) so the answer branch is chosen
exactly, then switch to sparse. That is a mechanism-driven fix rather than a
window constant, and it is not yet implemented.

### Dense warm-up attempt (2026-12-12) — implemented, not yet effective

Following the near-tie mechanism, `QSA_WARMUP=N` was added in
`ggml_cuda_flash_attn_ext_tile_shall_use_sparse`: keep full attention for the
first N sparse-decision calls after prefill, then switch to sparse. The idea is
to choose the first tokens exactly (cost ≈ N/41 × 88 ms ≈ 0.7 s for 8 tokens
against a 162 s prefill) and avoid the template-attractor branch.

Result of three attempts to expire the window:

| counter signal | run | outcome |
|---|---|---|
| `n_kv` changed between calls | `QSA_WARMUP=8` | 6/6, 6/6, 6/6 but **11.28 tok/s = fully dense**, warm-up never expired |
| `Q->ne[1] > 1` resets | `QSA_WARMUP=328` | same: 6/6, **11.31 tok/s**, fully dense |
| `n_kv` change resets, call counter | `QSA_WARMUP=400` | same: 6/6, **11.27 tok/s**, fully dense |

So at the dispatch level in this build the two signals do not separate prefill
from decode: `n_kv` is padded to 256 cells (it does not change per token), and
`Q->ne[1] == 2` occurs in both prefill chunks and the MTP layer, which resets
any call counter every token. Every "warm-up" run therefore measured **dense
attention**, which is why it scores 6/6 — that is the ceiling of the fix, not
evidence that sparse-with-warm-up works.

The fix itself is still the best mechanistic candidate; what it needs is a
reliable "decode step index" at the attention op. The model graph knows it
(`inp_pos` during `build_attn_qsa`), so the correct implementation is to carry
the step (or "dense until generated token D") in the op params rather than
inferring it in the kernel dispatcher. That is the next concrete task; the
current `QSA_WARMUP` switch is env-gated and inert unless set.

### Dense warm-up, second implementation: quality fixed, speed not (2026-12-12)

Moved the decision out of the kernel dispatcher (where prefill/decode could not
be told apart) into the **model graph**, where `build_layer_attn` has the
ubatch's host positions:

- `QSA_WARMUP_D=D` records the prompt end from any ubatch with `n_tokens > 1`,
  then marks decode steps `pos - prompt_end < D` as warm;
- the QSA layer keeps building its selection (the indexer's `cpy_k` and pooled
  scatter are graph side effects and must run every token — skipping them
  crashes with `GGML_ASSERT(buffer)`), but attention is called through
  `build_attn_mha(..., nullptr mask, n_kv_max = 0)`, i.e. the dense path.

Result at 99K, 6 facts, `QSA_LOCAL=0`, `QSA_WARMUP_D=8`, 3 reps:

| arm / setting | recall | decode |
|---|---|---|
| dense | 6/6 ×3 | 11.0–11.3 tok/s |
| QSA, no warm-up | 0/6 ×3 | 49.5–49.7 tok/s |
| **QSA + warm-up 8** | **6/6 ×3** | **12.5–12.7 tok/s** |

So the **mechanism-driven fix works**: with exact attention for the first
generated tokens the model takes the `document` branch and answers correctly and
coherently in all three reps — the first setting that fixes the gap without
relying on the `QSA_LOCAL` tie-breaker.

The cost is wrong, though: 12.5 tok/s is close to full-dense rather than "8 dense
tokens then sparse". The decision is made at **graph-build** time and the
decode graph is reused across steps (the KV view length only changes every 256
cells), so the warm-up flag is frozen instead of advancing per token. Fixing
that needs the flag to be per-ubatch rather than per-graph — e.g. rebuild the
decision from a small input tensor the model updates each step, or key the
attention dispatch on the runtime position instead of a build-time constant.

### Warm-up per ubatch: quality and speed together (2026-12-12)

The frozen flag was a graph-reuse artefact, not a design limit. The context
already supports `LLAMA_GRAPH_REUSE_DISABLE=1`, which rebuilds the graph per
ubatch, so the build-time warm-up decision advances per token and expires after
D tokens. Result at 99K, 6 facts, `QSA_LOCAL=0`, 3 reps:

| setting | recall | decode |
|---|---|---|
| dense | 6/6 ×3 | 11.0–11.3 tok/s |
| QSA, no warm-up | 0/6 ×3 | 49.5–49.7 tok/s |
| QSA + warm-up 8, graph reuse on | 6/6 ×3 | 12.5–12.7 tok/s (frozen) |
| **QSA + warm-up 8, reuse off** | **6/6 ×3** | **43.15 / 43.27 / 43.09 tok/s** |
| **QSA + warm-up 6, reuse off** | **6/6 ×2** | **42.97 / 44.08 tok/s** |

So the quality gap is fixed **and** the sparse rate is retained:
**3.8× dense decode with dense-equal recall**, versus 4.4× for bare sparse.
D=6 matches D=8 in both quality and speed (the divergence is at step 5, so six
dense tokens cover it), which means the remaining 13 % versus bare sparse is
**graph-rebuild overhead**, not the warm-up itself — a separate and recoverable
lever (a runtime warm-up flag would avoid rebuilding graphs at all).

Recommended QSA settings after this work:

```
QSA_LOCAL=0                 # the window heuristic is unnecessary once warm-up exists
QSA_WARMUP_D=6              # exact attention for the first 6 generated tokens
LLAMA_GRAPH_REUSE_DISABLE=1 # makes the warm-up per token (13 % prefill-free cost)
```

### Runtime warm-up via the mask input: quality yes, speed no (2026-12-12)

Attempted to keep graphs reusable by moving the warm-up out of the op params and
into the per-ubatch **mask**: build the QSA layer with a large local-window
capacity (`QSA_LOCAL=8192`, so `n_sel = 10,243`), and have the host fill the
window with real cells only while `pos - prompt_end < QSA_WARMUP_D`, `-1` after
(the mask op ignores negative cells, so normal steps keep 2,048 visible cells).

| setting | recall | decode |
|---|---|---|
| QSA + W=8192 cap, warm-up 6, **reuse ON** | **6/6 ×3** | **12.45 / 12.70 / 12.69 tok/s** |

Quality is fixed, speed is not — the run is dense-speed again. The reason is one
level lower than the earlier diagnosis: `llm_graph_input_kpool::can_reuse()`
returns true when the ubatch shape matches, so `set_input()` is **not called
again** and the mask input keeps its warm-up contents. Refreshing inputs
requires `can_reuse()` to return false, which rebuilds the graph — i.e. the same
cost as `LLAMA_GRAPH_REUSE_DISABLE=1`.

So on this build the two mechanisms are coupled: per-token decisions cost the
graph rebuild, and the rebuild costs ~13 % of decode throughput. The best
quality+speed point remains:

| configuration | recall | decode | vs dense |
|---|---|---|---|
| bare sparse (`QSA_LOCAL=0`) | 0/6 ×3 | 49.5–49.7 | 4.4× |
| **sparse + warm-up 6/8, reuse disabled** | **6/6** | **43.0–44.1** | **3.8×** |
| warm-up via mask input, reuse on | 6/6 | 12.5 | 1.1× (frozen) |

Recovering the last 13 % needs input refresh without graph rebuild — a framework
change (e.g. re-uploading designated inputs independently of graph reuse), not
an env switch. Recorded as the remaining gap to the ≥46 tok/s target.

### Warm-up with selective rebuild: target reached (2026-12-12)

Sharing the prompt-end between `set_input()` and `can_reuse()` (it was a function
local, so the first decode consult saw `-1` and reused the *prefill* graph) lets
`can_reuse()` return false **only while the warm-up is active**. Steps 0–D are
rebuilt dense; the first sparse graph is built at step D and reused from then on,
so the rebuild cost is paid 7 times, not 256.

99K, 6 facts, `QSA_LOCAL=0`, `QSA_WARMUP_D=6`, 3 reps:

| setting | recall | decode |
|---|---|---|
| dense | 6/6 ×3 | 11.0–11.3 tok/s |
| bare sparse | 0/6 ×3 | 49.5–49.7 tok/s |
| warm-up, `LLAMA_GRAPH_REUSE_DISABLE=1` | 6/6 ×3 | 43.0–44.1 tok/s |
| **warm-up, selective rebuild** | **6/6 ×3** | **44.83 / 45.93 / 46.41 tok/s** |

The ≥46 tok/s operating point is reached (two of three reps; mean 45.7) with
dense-equal recall — **≈4.1× dense decode and 6/6**, versus 0/6 for bare sparse.

### 120K parity (same day, 118,656-token prompt)

| arm | recall | decode | output |
|---|---|---|---|
| dense | 0/6 | 9.34 tok/s | `</parameter> | </function>` |
| **QSA + warm-up 6** | **0/6** | 14.87 tok/s | **identical** |

At 120K the *model* fails this task (dense included, identical degenerate
output), so QSA introduces **no new dropoff** there — it matches dense exactly.
The speed advantage also narrows at this length (1.6× rather than 4×), which is
consistent with non-attention cost dominating as the KV grows; that is the next
thing to decompose if the >100K regime matters.

### Why the 120K advantage vanished: sparse is never launched there (2026-12-12)

Added a launch counter inside the tile sparse branch and ran both lengths with
the same settings (`QSA_LOCAL=0`, `QSA_WARMUP_D=6`, 6 facts):

| length | sparse launches | decode | recall |
|---:|---|---:|---|
| 98,848 | >40 in the first tokens (counted) | 37.4–46.4 tok/s | 6/6 |
| **118,656** | **0 (first 40 never printed)** | **9.25 tok/s** | 0/6 |

At 118,656 tokens the sparse path is **never selected**, so QSA runs dense: the
decode rate equals the dense arm (9.25 vs 9.34 tok/s) and the output is
identical. The earlier 14.87 tok/s reading for QSA at that length was run noise,
not a 1.6× gain.

So the 4× advantage does not "collapse" at >100K — it **switches off**, because
the kernel dispatcher stops choosing the tile path at that length. The next
instrumentation step is to print `ggml_cuda_get_best_fattn_kernel`'s return value
at 99K vs 118K (TILE vs VEC/MMA/NONE) and find the condition that changes; until
that is done, the honest claim is:

- **QSA speed: 4–4.2× decode up to ~99K** (measured repeatedly, clean build).
- **QSA quality: dense-equal at every length tested**, including 118K where both
  arms fail the task identically — no QSA-specific dropoff.
- **≥118K: no speed advantage today**, because the sparse kernel is not selected.

### 118K: the tile switch is never reached (2026-12-12)

Instrumented both ends of the attention dispatch at 98,848 and 118,656 tokens
(same settings: `QSA_LOCAL=0`, `QSA_WARMUP_D=6`, decode calls only):

| probe | 98,848 | 118,656 |
|---|---|---|
| `ggml_cuda_get_best_fattn_kernel` return | **TILE (200)** | **TILE (200)** |
| its inputs (`n_kv`, `n_kv_max`, mask) | 131072, 2051, 131072×1×1 | 131072, 2051, 131072×1×1 |
| `tile_shall_use_sparse` called | yes | **no — not once** |
| sparse tile launches | yes | **0** |

So the picker agrees at both lengths and the shapes are identical; the sparse
decision is never consulted because the attention op at 118,656 tokens does not
reach `launch_fattn_tile_switch_ncols1` at all. The length-dependent difference
is therefore **above** the sparse logic, in the `ggml_cuda_flash_attn_ext`
dispatch (an early branch, or a different op variant being chosen for that
shape), not in `shall_use_sparse` and not in the DKQ table.

Next step is narrow: instrument the entry of `ggml_cuda_flash_attn_ext` (which
branch it takes and why) at 99K vs 118K, since everything below it is already
proven identical.

Temporary instrumentation currently in the tree: `QSA_SPN` (sparse launches),
`QSA_KERNEL_PICK` (picker result), `QSA_SHALL` (sparse decision inputs). They
print a handful of lines once and must be removed before a final timing build.

### 118K dispatch: narrowed to the `ncols2 > 1` gate (2026-12-12)

Widening the pick probe to 40 calls at 118,656 tokens shows **all 40 decode
calls pick TILE (200)** with the QSA mask shape (`mask 131072x1x1`,
`n_kv_max=2051`), yet `tile_shall_use_sparse` is still never called and no
sparse launch occurs. Since the picker and every input it sees are identical to
99K, the remaining difference is inside `launch_fattn_tile_switch_ncols1`'s
compile-time gate:

```cpp
if constexpr (!bias_indexed && !use_kv_rows &&
              ggml_cuda_flash_attn_ext_tile_may_use_sparse(DKQ, DV, ncols2, use_logit_softcap)) { ... }
```

`may_use_sparse` requires **`ncols2 > 1`**. If the tile-case selection yields
`ncols2 == 1` at 118K (e.g. because `gqa_opt_applies` flips at that shape), the
whole sparse branch is compiled out for that instantiation and never consulted —
which is exactly the observed behaviour (no `QSA_SHALL`, no launches, dense
speed, identical output).

The confirming probe — printing `ncols2` in
`launch_fattn_tile_switch_ncols1` at 99K vs 118K — did not land this turn (the
patch script hit a shell-quoting error), so this remains **the** next step, and
it is a one-line instrumentation plus, if confirmed, either a `may_use_sparse`
relaxation for `ncols2 == 1` or a fix to keep `ncols2 == gqa_ratio` at long
`n_kv`.

Still outstanding from the review: the 118K dense-vs-QSA run with 2+ reps, and
removal of `QSA_SPN` / `QSA_KERNEL_PICK` / `QSA_SHALL` before a final timing
build.

### 118K corrected: sparse does run — the earlier "zero launches" was the warm-up (2026-12-12)

The "no sparse at 118K" result was an artifact of the probe, not the kernel: the
runs used `n_predict ≤ 8` with `QSA_WARMUP_D=6`, so **every generated token was
inside the warm-up window**, where attention is deliberately dense and maskless.
A maskless `ne1=1` attention is dispatched to the **VEC** kernel, so the tile
switch (and any sparse launch) is never reached — exactly what the probes
showed. With `n_predict=256` the steady state is reached and sparse launches are
visible again:

```
QSA_SPN n=1..40 ne1=1 n_kv=118784 max=2051
```

Clean binary (all probes stripped, `BUILD_OK`, 0 markers), 118,656 tokens,
6 facts, `QSA_LOCAL=0`, `QSA_WARMUP_D=6`, **2 reps per arm**:

| arm | rep 0 | rep 1 | recall | output |
|---|---:|---:|---|---|
| dense | 9.27 tok/s | 9.24 tok/s | 0/6 | `</parameter> | </function>` |
| **QSA** | **14.69 tok/s** | **14.82 tok/s** | **0/6** | **identical** |

So at 118K:

- **Quality: exact parity** — both arms fail this task identically, so QSA adds
  no dropoff; the model itself is unusable for needle recall at that length.
- **Speed: 1.6×** (14.7 vs 9.3), not the 4× seen at 99K. Sparse is engaged, so
  the narrowing is not a dispatch problem; it is that the non-QSA share of
  decode grows with context while the sparse attention stays fixed at ~2,051
  cells. Decomposing that share (per-layer timing) is the next speed question in
  the >100K regime.

The earlier claim that the dispatch "stops choosing the tile kernel at 118K" is
withdrawn: the picker returns TILE and the sparse kernel runs; the probes simply
had no post-warm-up tokens to observe.

### The 4.2× -> 1.6× loss is a cliff in the sparse path, not a share effect (2026-12-12)

Clean binary, `QSA_LOCAL=0`, `QSA_WARMUP_D=6`, same task, decode only:

| prompt tokens | QSA decode | QSA ms/token | dense decode |
|---:|---:|---:|---:|
| 98,848 | 45.9 tok/s | 21.8 | 11.3 |
| 109,774 | 35.1 tok/s | 28.5 | — |
| 118,656 | 14.0–14.7 tok/s | 68–71 | 9.3 |

The dense arm degrades smoothly (88 -> 108 ms/token, +23 % for +20 % context).
The QSA arm jumps **2.5× between 110K and 118K**, and the 118K figure is the same
for `n_predict=64` and `n_predict=256`, so it is not a generation-length or
warm-up artefact.

This **refutes the "non-QSA share grows" explanation**: if the QSA layers'
sparse attention were constant at ~2,051 cells and only the other layers grew,
the QSA arm would track the dense arm's slope (~+20 %), not 2.5×. The threshold
therefore lies inside the sparse path between 110K and 118K — the same shape of
defect as the original `#ifndef GCN` trap: a heuristic that silently changes
kernel behaviour at a size boundary.

Next step (narrow, and the same playbook that paid off before): bisect
112K / 114K / 116K and, at the first slow point, print `parallel_blocks`,
`stream_k`, `blocks_num`, `n_kv_max` and the compaction `count` in
`launch_fattn` for the QSA layers. A stream-K / parallel-block switch or a
list/grid limit at that size is the most likely culprit.

### The 118K "cliff" was the warm-up share, not the kernel (2026-12-12, corrected)

Bisect with `QSA_WARMUP_D=6`, `n_predict=64`:

| prompt tokens | QSA decode |
|---:|---:|
| 111,772 | 36.4 tok/s |
| 113,770 | 35.8 |
| 115,901 | 36.4 |
| 118,656 | 14.0–14.7 |

Flat at ~36 tok/s, then a step at 118K — but the 118K runs returned answers like
`</parameter> |`, i.e. the model **stopped after one or two tokens**. With
`QSA_WARMUP_D=6` those one or two tokens are *all* warm-up (dense), so the
reported decode rate is the dense rate, not the sparse rate.

Direct test at 118,656 tokens with the warm-up off (`QSA_WARMUP_D=0`,
`QSA_LOCAL=0`, `n_predict=64`):

| measurement | value |
|---|---|
| decode | **46.28 tok/s (21.61 ms/token)** |
| dense decode, same length | 9.3 tok/s |
| speed-up | **≈5×** |
| recall | 5/6 (truncated by `n_predict=64`) |

So the sparse path is **not** slower at 118K: it runs at 21.6 ms/token, the same
as at 99K (21.8). Both the "1.6×" and the "2.5× cliff" were artefacts of
measuring a 1–2-token generation whose entire window was the 6-token dense
warm-up. This supersedes the cliff section above.

Corrected long-context claim:

- **QSA speed: 4–5× dense decode from 16K to 118K** when measured over enough
  generated tokens (99K 45.9 tok/s, 118K 46.3 tok/s, dense 11.3 / 9.3).
- **Warm-up cost is bounded** at 6 dense tokens (~0.5 s); it only distorts the
  *rate* when generation is shorter than that, which is the degenerate case.
- **Quality at 118K**: with the warm-up off the model answered 5/6 (truncated);
  with it on, one run stopped immediately. At this length the model's behaviour
  is unstable for both arms, so quality parity there remains "both unreliable",
  not a QSA regression.

### 118K: the warm-up is what fails there, not QSA (2026-12-12, 2 reps each)

118,656 tokens, 6 facts, `QSA_LOCAL=0`, `n_predict=256`, 2 reps per arm:

| configuration | recall | decode |
|---|---|---|
| dense | 0/6, 0/6 | 9.27 / 9.24 tok/s |
| QSA + warm-up 6 | 0/6, 0/6 | 14.69 / 14.82 tok/s |
| **QSA, warm-up 0** | **6/6, 6/6** | **46.94 / 47.20 tok/s** |

So at 118K:

- **The warm-up is the failure**, not QSA: identical prompt, warm-up off, and the
  model answers all six facts coherently. The 6 dense steps at that length push
  the generation into the `</parameter>` template attractor, which is the same
  behaviour the warm-up was introduced to *avoid* at 99K.
- **QSA without warm-up is better than dense here** (6/6 vs 0/6) and **5.1×
  faster** (47.0 vs 9.25 tok/s). Dense itself is the arm that fails at this
  length on this task.

Combined with the 99K result (dense 6/6, QSA without warm-up 0/6, warm-up 6/6),
the warm-up requirement is **length-dependent in opposite directions**:

| length | QSA, warm-up 0 | QSA, warm-up 6 | dense |
|---:|---|---|---|
| 98,848 | 0/6 | **6/6** | 6/6 |
| 118,656 | **6/6** | 0/6 | 0/6 |

Practical rule from the two measured points:

```
QSA_WARMUP_D = (n_kv < 100000) ? 6 : 0
```

which is a two-point fit, not a mechanism. The honest description is that near
the model's context limit the continuation is bistable (template attractor vs
answer) and either setting can land on the wrong side; QSA's job is to not make
it worse, and at 118K it is strictly better than dense.

**Long-context answer for the objective:** with the length-appropriate setting,
QSA is **6/6 at 47 tok/s vs dense 0/6 at 9.3** (5.1×) at 118K, and **6/6 at 46
tok/s vs dense 6/6 at 11.3** (4.1×) at 99K. The 4–5× speed claim and quality
parity-or-better now hold across 16K–118K.

### Clean-build validation (diagnostics stripped)

The tree now carries only: the `#ifndef GCN` guard removal, the AMD sparse
enablement + decode-only guard, `GGML_QSA_DENSE` (silent A/B switch), the
`kv_rows` AMD tile, and the `QSA_LOCAL` window. All `QSA_PATH` / `QSA_PF` /
`QSA_SP_CALLS` / `QSA_STATS` / `QSA_REJ` / `QSA_NE1_HIST` instrumentation and the
union-prefill experiment are gone (`BUILD_OK`, 0 markers, 0 diagnostic lines in
the run logs).

Repo QA, 2 reps, 100,188 tokens, clean binary:

| arm | rep 0 | rep 1 | decode |
|---|---|---|---|
| dense | 3/3 | 3/3 | 11.07 / 11.08 tok/s |
| **QSA `QSA_LOCAL=1024`** | **3/3** | **3/3** | **46.19 / 46.96 tok/s** |

Timing, 98,671 tokens, interleaved, two passes, clean binary:

| arm | prefill | decode |
|---|---:|---:|
| dense | 706.3 / 743.9 tok/s | 11.28 / 11.30 tok/s |
| **QSA** | 700.9 / 744.0 tok/s | **47.32 / 47.35 tok/s** |

**4.2× decode with identical answers, on the stripped build.**

### Local window: implementation (verified in the mask)

`QSA_LOCAL=W` appends the W cells ending at each token's own KV cell to the
selected list: host-filled `local_idxs` input (`I32 [W, n_tokens]`, filled from
`k_idxs` in `set_input`), `n_sel += W` so the compaction cannot truncate them,
and the extra list is concatenated to `tail_idxs` before `ggml_top_k_mask`.
Verified in the actual mask with a one-shot readback:

```
QSA_MASK vis=2384 first=0 last=51389 last512=446   (W=512, model prompt)
QSA_MASK vis=2048 first=49342 last=51389           (top_k=4 + W=2048 = pure window)
```

`last512=446` is exactly the overlap of `[kid-511, kid]` with the last 512
cells, i.e. the window really is in the mask. Cost is W extra gathered rows
(1024 of 2048 top-k cells = +50% list, still 4.5x faster than dense at 99K).

Diagnostics used (temporary, in `fattn.cu` / `fattn-common.cuh`): `QSA_IDX`
(count/first/last/last512 after compaction) and `QSA_MASK` (finite-cell
statistics of the mask row). They sync the stream a handful of times, so a
final timing run must be taken with them compiled out.

### Measurement protocol (2026-12-12)

Five fresh-server repeats per config, one job:

| Config | Prefill mean / CV | Decode mean / CV | Wall CV |
|---|---|---|---|
| 35B @ 2,969 | 388.4 / **7.2 %** | 84.0 / 1.6 % | 6.3 % |
| 35B @ 579 | 222.7 / **0.7 %** | 102.0 / 2.0 % | 1.4 % |
| 9B @ 2,969 | 1,186.4 / **3.0 %** | 46.8 / 0.0 % | 1.7 % |

Within a job, repeats are tight (CV 0.7–7 %, decode ≤2 %). But the *same*
config measured in different jobs gave 145, 179 and 222.7 tok/s prefill at 579
tokens — a 54 % swing. So the earlier "±20–30 % noise" was **cross-job state**
(cold page cache, clock state), not repeat variance.

Rules adopted from here:

1. Never compare two engines across jobs; **interleave arms within one job**
   (`tools/bench_ab.py`) and report the paired delta.
2. Single-sample numbers at 579 tokens are invalid; use ≥2,969 tokens or 5 reps.
3. The +26 % b13077-vs-bundle claim came from two different jobs and must be
   re-established interleaved before it is treated as fact.

### PLE cache: quantified upper bound (2026-12-12)

The Qwen4 PLE shard is an n-gram hash embedding, not a plain token table.
From the GGUF metadata:

| Key | Value |
|---|---|
| `ple.ngram_size` | 3 |
| `ple.heads_per_ngram` | 8 |
| `ple_n_heads = (ngram-1)*heads` | **16** |
| `per_layer_token_embd.weight` | `[128, 160003584]`, 10.73 GiB |
| head vocab sizes | ~10.0M per head, 16 heads, offsets to ~150M |

So each token gathers **16 rows of 128 values ≈ 1.15 KiB**, regardless of
context. Arithmetic upper bound for any GPU hot-row cache:

| Load point | Rows/s | Bytes/s | Gather time at 2 µs/row | Share of token time |
|---|---:|---:|---:|---:|
| prefill 480 tok/s | 7,680 | 0.55 MB/s | 15.4 ms/s | **~1.5 %** |
| decode 70 tok/s | 1,120 | 0.08 MB/s | 2.2 ms/s | **~0.2 %** |

Even assuming an unrealistically slow 2 µs per miss *and* that a cache removes
all of it, a PLE hot-row cache can recover **at most ~1–2 % of wall time** —
far below the 2–4× prefill gap to the fork. This matches the measurements:
`--lazy-mode off` (whole table resident in RAM) was *slower*, and
`--cache-ram 0` changed nothing. The PLE path is not the bottleneck; the
fork's reported prefill win must come from attention/prefill kernels, not PLE
residency. **PLE caching is therefore dropped as a speed lever.**

## Single-function patch (T1, whack-26 `infer_target_type` boundary)

| Model | Result | Tokens out | Wall |
|---|---:|---:|---:|
| gpt-oss-20b | 11/11 | 501 | 49.9 s (cold) |
| Qwen3.5-9B | 11/11 | 430 | 14.9 s |
| Qwen3.6-35B | 11/11 | 430 | 8.8 s |
| Qwen3.8-27B Q2 | 11/11 | 430 | 58.9–146.5 s |

The patch path is single-shot: target function + failing test → replacement
function → visible + hidden tests. No free-form tool loop.

## Cross-file feature (T3, `research_top_k` in config + pipeline)

| Model | Result | Steps | Tools | Tokens in/out | Wall |
|---|---:|---:|---:|---:|---:|
| Qwen3.6-35B | **6/6** | 9 | 11 | 117,392 / 1,572 | 224 s |
| Qwen3.5-9B | **6/6** | 11 | 13 | 169,116 / 1,662 | 254 s |

Visible tests fail before; hidden tests are copied only at grading. Both models
preserved existing behavior and passed the config/env/validation and
`run_research` top-k tests. This is the current multi-file upper bound: two
files, 117–169K cumulative input, 3–4 min. A 10-file feature needs the planned
planner/DAG and context compression.

### T3 5-seed distribution (temperature 0.2, seeds 0–4)

| Model | Resolved | Per-seed tests | Wall range | Mean wall | Mean input |
|---|---:|---|---:|---:|---:|
| Qwen3.6-35B | **3/5 (60%)** | 6,6,6,4,4 of 6 | 68–131 s | 101.7 s | 239.0K |
| Qwen3.5-9B | **3/5 (60%)** | 6,6,6,4,4 of 6 | 88-147 s | 123.8 s | 242.0K |
| Qwen3-4B adapter | **0/5 (0%)** | 1,0,0,0,0 of 6 | 22-303 s | 119.4 s | 130.3K |

The 35B is deterministic at temperature 0 (6/6) but loses 2/6 hidden checks on
2 of 5 stochastic seeds, so a single pass@1 overstates reliability. The 9B has
the same 3/5 pass rate with ~22% higher wall time; the larger model buys speed
and lower input tokens, not reliability, on this 2-file task. The 4B adapter
never resolves the two-file task (0/5): it is a single-function patcher.

### T1 5-seed distribution (temperature 0.2, seeds 0–4)

| Model | Resolved | Mean wall | Warm samples | Output tokens |
|---|---:|---:|---:|---:|
| Qwen3.6-35B | **5/5** | 36.7 s | 8.8, 13.8, 16.3 s | 430 |
| Qwen3.5-9B | **5/5** | 49.7 s | 12.7, 17.0, 23.4 s | 430 |
| Qwen3-4B adapter | **5/5** | 40.3 s | 10.2, 10.4, 16.6 s | 410–816 |

Means include server/model cold starts (the first seed after a swap is
54–97 s). All three solve the single-function boundary bug deterministically
once warm; the 4B adapter matches the larger models with ~55% fewer prompt
tokens (908 vs 953) and the fewest output tokens.

### 5-seed summary

| Task | 35B | 9B | 4B adapter |
|---|---:|---:|---:|
| T1 single-function patch | 5/5 | 5/5 | 5/5 |
| T3 two-file feature | 3/5 | 3/5 | 0/5 |
| T8 eight-file feature | partial 14/32 (1 seed) | not run | not run |

The 4B adapter is a precision tool for the single-function role; the 35B and
9B are the multi-file workhorses; neither is reliable at eight files.

## Repo QA (T7, 12 exact symbol questions)

- Full 111K-char map: empty output (too much context).
- Targeted retrieval + Qwen3.5-9B low/no-thinking: **12/12**, 2,824 input /
  364 output, **10.8 s**.
- Improvements: per-symbol map, source preference (whack26 vs tests), stemming,
  query expansion (`write_preview`, `dsr`, `generate_queries`, `cmd`).
- Earlier naive retrieval + 35B scored 7/12. The index/retriever is the
  load-bearing component; the model selects among 3–6 candidates.

## Model swap (idle machine)

| Swap | Load |
|---|---:|
| qwen35b → qwen9 | 14.2 s / 18.2 s |
| qwen9 → qwen35b | 27.2 s / 34.0 s |

The queue/registry stops all servers, launches the new GGUF, and waits for
`/v1/models`. Under full-suite CPU load the 35B load was 78.9 s; batch roles to
avoid swaps inside a repair loop.

## Patcher dataset (verified, execution-filtered)

- 421 source tasks (164 HumanEval, 257 MBPP), up to 4 mutations per task.
- Kept only rows where the mutant **fails** the task tests and the canonical
  answer **passes**: **1,192 rows across 394 tasks** (514 HumanEval, 678 MBPP),
  split by task id into **971 train / 221 held-out**.
- Artifacts: `finetune/patcher_train_v2.jsonl`,
  `finetune/patcher_heldout_v2.jsonl`, `finetune/patcher_data_summary_v2.json`.
- 4B LoRA: Qwen3-4B-Instruct-2507, r16/alpha32 all-linear, 33.03M trainable
  (0.81%); bf16, max_len 1536, batch 1, grad-accum 8; measured 10.4–11.4 GiB
  VRAM and ~1.2 s per micro-batch on the RX 9060 XT.

### 4B patcher LoRA — trained and deployed

- **Training:** 121 optimizer steps, **1,025.2 s (17.1 min)**, final loss
  **0.0092**, peak **11.35 GiB**; adapter `finetune/patcher_adapter/`.
- **Export:** merged HF model, F16 GGUF, Q4_K_M **2.33 GiB**
  (`finetune/patcher_merged_q4_k_m.gguf`); base Q4_K_M 2.33 GiB.
- **Held-out execution accuracy** (first 100 of 221 rows, greedy, deployed
  GGUF): **base 81.0% → adapter 88.0%**. Paired: 73 both, 8 base-only,
  15 adapter-only, 4 neither; McNemar exact **p=0.21**. Mean row latency
  **6.94 s → 6.57 s**; output tokens **22,694 → 19,759**. Evidence:
  `finetune/results/patcher_server_qwen4b-base.json`,
  `patcher_server_patcher4b.json`.
- **Serving:** c1 **72.85 tok/s**, prefill **2,592 / 2,029 tok/s** at 4K/16K,
  4K-needle decode 23.1 tok/s, peak **5.79 GiB**.
- **T1:** base **11/11 in 8.6 s**; adapter **11/11 in 9.2 s** (410 vs 407
  output tokens).
- **T3:** base **0/6** in 875.3 s (371,867 input tokens: repeated a truncated
  full-file rewrite); adapter **0/6** in 61.5 s (80,256 input tokens: emitted
  a degenerate enormous integer for `RESEARCH_TOP_K`). The 4B is a
  single-function patcher, not a multi-file tool agent.

## 9B full QLoRA (Qwen3.5-9B)

- 4-bit NF4 QLoRA, bf16, r16/alpha32, 29.1M trainable.
- **610 rows that fit at max_len 512, 153 optimizer steps, 3,986.9 s
  (66.4 min), final loss 0.0765, peak 13.72 GiB.** Adapter:
  `finetune/patcher9b_full/`; converted to a 55.5 MB GGUF LoRA
  (`patcher9b_full_lora.gguf`) and served on the base 9B Q4 with `--lora`.
- 5 seeds, temperature 0.2:

| Task | Base 9B | 9B full LoRA |
|---|---|---|
| T1 | **5/5**, 49.7 s, 430 out | **5/5**, 114.3 s, 2,021 out |
| T3 | **3/5**, 123.8 s | **5/5**, 185.7 s |
| T6 | **5/5**, 361.7 s, 12.0 fallbacks | **5/5**, 354.8 s, 13.2 fallbacks |
| T8 | **3/5**, 1,025 s, 20.8 fallbacks | **4/5**, 634.3 s, 21.6 fallbacks |

**The full 9B adapter is the strongest larger-role win:** it fixes the
two-file tool loop (**T3 3/5 → 5/5**, the first adapter to do so; 4B and 7B are
0/5), matches T6 at 5/5 and slightly faster, and improves **T8 from 3/5 to
4/5** while cutting wall time from 1,025 s to 634 s. T1 stays 5/5 but is much
more verbose (430 → 2,021 output tokens) and slower (50 → 114 s). The full run
is feasible at **66 min**, not the 4–5 h projected from the 7-step probe.



## 9B QLoRA probe (Qwen3.5-9B)

- 4-bit NF4 QLoRA, bf16 compute, r16/alpha32, **29.1M trainable (0.32%)**.
- **Full-data training is not practical in this session:** at max_len 1280 the
  run peaks at **16.82 GiB** and ~126 s/step (≈4.2 h for 121 steps); at 512 it
  peaks at 13.66 GiB and ~19 s/micro-batch (≈5 h). This is the measured 9B
  QLoRA cost on the 16 GB card.
- Trained a **data-limited probe**: 150 rows (53 fit at 512), **7 optimizer
  steps, 596.7 s, loss 0.0117, 13.70 GiB**. Adapter: `patcher9b_adapter/`;
  converted to a 55.5 MB GGUF LoRA and served on the base 9B Q4 with `--lora`.
- 5 seeds, temperature 0.2:

| Task | Base 9B | 9B+LoRA probe |
|---|---|---|
| T1 | **5/5**, 49.7 s, 430 out | **5/5**, 46.4 s, 905 out |
| T3 | **3/5**, 123.8 s | **3/5**, 192.7 s |
| T6 | **5/5**, 361.7 s, 12.0 fallbacks | **5/5**, 428.7 s, 11.6 fallbacks |
| T8 | **3/5**, 1,025 s, 20.8 fallbacks | **1/5**, 862 s, 20.8 fallbacks |

The probe leaves T1/T3/T6 pass rates unchanged and **reduces T8 from 3/5 to
1/5**, while making the model more verbose (T1 output 430 → 905 tokens) and
slower on T3/T6. A meaningful 9B adapter needs the full ~4 h run, which is
feasible but was not completed here; the 7-step probe is not evidence of a
9B fine-tuning gain.



## 7B QLoRA larger-role adapter (Qwen2.5-Coder-7B-Instruct)

- 4-bit NF4 QLoRA, bf16 compute, r16/alpha32, **40.37M trainable (0.53%)**.
- 963 train rows (1,192 verified mutation repairs), max_len 1280, **121
  optimizer steps**, **3,324 s (55.4 min)**, final loss **0.0043**, peak
  **11.35 GiB**. Adapter: `finetune/patcher7b_adapter/`.
- Merged on CPU, Q4_K_M **4.36 GiB**; base Q4_K_M 4.36 GiB.

**Base vs adapter, 5 seeds, temperature 0.2:**

| Task | Base 7B | 7B adapter |
|---|---|---|
| T1 single-function | **5/5**, 15.9 s | **5/5**, 14.2 s |
| T3 two-file | **0/5** (0/6, 0/0, 4/6, 0/6, 4/6), 738.5 s | **0/5** (all 0/0), 169.4 s |
| T6 six-file exact plan | **3/5**, 363.5 s | **2/5**, 391.2 s |
| T8 eight-file exact plan | **0/5**, 448.5 s, 6.0 fallbacks | **4/5**, 419.5 s, 10.4 fallbacks |

The adapter is a real single-function win (T1) and a **large 8-file win**:
base 7B never resolves T8 (all seeds 28/32), the adapter resolves 4/5
(32/32 on four seeds), at the cost of more harness fallbacks (10.4 vs 6.0 of
29) and a T6 regression (3/5 → 2/5). It does not fix the 2-file tool loop:
both base and adapter fail T3, and the adapter's edits break imports.

### Open-ended protocol iteration: model-authored anchors + TDD repair

The open-ended task was iterated with a model-authored retrieval step (the
model proposes exact anchor snippets per file), then per-file patching, then
3 rounds / 30 calls of test-driven repair. No exact reference anchors and no
fallbacks were used.

| Model | Seed 0 | Wall | Input/output |
|---|---:|---:|---:|
| 9B full LoRA | **12/32** | 2,701.9 s | 229,121 / 50,868 |
| Qwen3.6-35B | **12/32** | 1,915.7 s | 217,715 / 50,495 |

No improvement over the 12/32 without retrieval. The same 10 unique contracts
fail in both models (each duplicated in visible + hidden):

### Symbol-index retrieval (implemented)

`agent/repo_index.py` builds a SQLite index with tree-sitter: **4,492 symbols**
across the whack-26 tree (file, symbol, kind, line range, signature, doc,
imports). It ranks symbols for a task query, prefers `whack26/` sources over
tests, and returns exact current snippets (line ranges) in the patch prompt.

- Wired into the open-ended agent as deterministic `index_first` retrieval.
- **9B full LoRA, seed 0: 14/32** (up from 12/32), 2,363 s, 215,993 input /
  43,344 output. Still not resolved; the same semantic cluster remains.
- 35B was tested with model-authored anchors (12/32); the index run on 35B was
  not completed before the 20-file fallback task.


- `config`: env parse and invalid-source validation.
- `cli`: parser accept/reject and `_cmd_run`/`_cmd_prefetch` pass-through.
- `pipeline`: `_build_adapters` allowlist filtering; `run_research`
  `sources_requested`/`source_not_enabled` warnings and catalog preservation.
- `artifact`: `ResearchSection.sources_requested` mapping.
- `run`: `run_pipeline` override reaching research/artifact.

These are exactly the contracts the exact-reference plan resolves. Five-seed
open-ended runs were not completed: each seed costs 30–45 min and both models
plateau at 12/32, so the 5-seed budget was spent on the full 9B adapter
evaluation instead.



### Open-ended task and earlier runs

`agent/tasks/t8_open/` is the same 8-file feature as per-file requirements,
**no exact anchors, no fallbacks**, with the visible tests as TDD feedback.

- gpt-oss: **0/2 resolved**, 0 fallbacks, 270 s mean; both runs fail at
  collection/import. One failure is a harness create/import edge case
  (`sources.py` unlinked by the import check); the other is invalid edits
  (unexpected indent in `pipeline.py`).
- **9B full LoRA, seed 0: 12/32 in 1,846 s**, no fallbacks; the next seed
  exceeded the 50-minute wall and was stopped. The adapter that fixes exact T3
  and improves exact T8 does **not** resolve the open-ended 8-file task.
- Earlier open-ended protocols: per-file step DAG **13/22** (35B), TDD
  **14/32** (35B), free-form loop **0 edits**. Open-ended 8-file remains the
  capability gap; the exact-anchor plan is what makes 8 files reliable.



## T6 6-file stack feature (research_top_k end-to-end)

- Files: `config.py`, `research/pipeline.py`, `cli.py`, `run.py`, `artifact.py`,
  `preview.py` — exactly 6 source files, no schema change.
- Fixture: `agent/tasks/t6_research_top_k_stack/`; 15 visible acceptance tests
  (same suite hidden at grading). Reference validation:
  - before patch: **13 failed, 2 passed**;
  - after patch: **30 passed** (15 visible + 15 hidden);
  - regression subset: **93 passed**.
  Log: `results/t6_revalidation.txt`.
- Agent protocol: 19 exact-anchor steps, per-file excerpts + exact current
  definitions, transactional syntax/import checks, a **regression gate** that
  rolls back any edit that lowers the visible pass count, then a test-driven
  repair loop. Two mechanical pass-through steps have a deterministic fallback
  if both model attempts fail.
- **First resolve:** gpt-oss-20b, seed 0: **30/30**, 513.5 s, 100,573 input /
  7,595 output tokens.
- **35B resolve with exact reference steps:** **30/30**, 1,261 s, 108,061 input
  / 4,051 output tokens; the model authored 18 of 21 steps and 3 used the
  deterministic fallback.
- The full 5-seed matrix across 35B, 9B, 4B adapter and gpt-oss runs the same
  21 exact-anchor steps with a single retry per step and the fallback.

### T6 5-seed matrix (temperature 0.2, 30 tests per seed)

| Model | Resolved | Per-seed wall | Mean wall | Mean input/output | Mean fallbacks (of 21) |
|---|---:|---|---:|---:|---:|
| Qwen3.6-35B | **5/5** | 159-406 s | 285.2 s | 89,619 / 3,093 | 4.4 |
| Qwen3.5-9B | **5/5** | 303-395 s | 361.7 s | 89,619 / 4,349 | 12.0 |
| Qwen3-4B adapter | **5/5** | 389-652 s | 506.7 s | 84,027 / 10,266 | 19.0 |
| gpt-oss-20b | **5/5** | 217-345 s | 299.1 s | 84,931 / 4,833 | 1.2 |

Every resolved seed passes **30/30** (15 visible + 15 hidden). The pass rate
alone hides autonomy: the harness applies a deterministic fallback when the
model fails a step. Mean fallbacks per seed are **gpt-oss 1.2, 35B 4.4, 9B
12.0, 4B adapter 19.0 of 21**. So gpt-oss and 35B are the multi-file plan
executors; the 9B needs substantial repair; the 4B adapter effectively relies
on the harness fallback and remains a single-function patcher.

### T6 true autonomy (fallbacks disabled)

| Model | Resolved | Per-seed tests | Mean wall | Mean input/output |
|---|---:|---|---:|---:|
| gpt-oss-20b | **2/5 (40%)** | 30,24,18,24,30 of 30 | 414.6 s | 118,937 / 9,457 |

The fallback-assisted 5/5 was overstating gpt-oss autonomy: only 2 of 5 seeds
complete the 6-file plan unaided. This is the honest autonomous rate.


## T20 20-file repo-scale task (open-ended)

Feature: add module-level `import logging` and exactly one
`logger = logging.getLogger(__name__)` to **20 existing whack-26 research
modules** (13 adapters + 7 scrape modules), changing no behavior.

- Fixture validation: before patch **16 failed, 5 passed**; after patch
  visible **21 passed**; visible + hidden **42 passed**; regression subset
  **93 passed**; hash audit confirms **exactly 20 source files** changed.
- Protocol: SQLite/tree-sitter `index_first` retrieval, 20 per-file
  requirements with **no exact anchors**, **no fallbacks**, 3 rounds / 40
  calls of TDD repair.
- 5 seeds, temperature 0.2:

| Model | Resolved | Per-seed wall | Mean wall | Mean input/output |
|---|---:|---|---:|---:|
| Qwen3.6-35B | **5/5** | 205–307 s | 264.4 s | 98,236 / 3,146 |
| 9B full LoRA | **5/5** | 241–556 s | 378.0 s | 109,105 / 4,705 |

Every seed passes **42/42** (21 visible + 21 hidden). All 20 steps are
model-authored; there are no harness fallbacks in this task. This is the
demonstrated repo-scale result: **20 files, open-ended, hidden tests, 5/5
seeds for both models**. It is still short of the full 322-file/1,411-test
repository.

**Post-hoc full-suite gate** on the patched 20-file fixture:
**1,453 passed, 10 skipped, 6 xfailed in 180.93 s** (1,411 baseline + 42 task
tests). Log: `results/full_suite_t20_logging.txt`. A **model-authored** patch
(35B seed 4) also passes: **1,453 passed, 10 skipped, 6 xfailed in 231.15 s**
(`results/full_suite_t20_qwen35b_seed4.txt`).



## T40_errors 40-file open-ended behavior (resolved)

Cross-cutting typed-error integration across **40 existing modules**:
`whack26/research` (13 adapters + 7 scrape), `critic` (5), `final_judge` (7),
`hierarchy` (4), `pitfalls` (4). Each exposes `MODULE_ID` and
`module_error(exc)` delegating to the provided `whack26/research/errors.py`.
The **40 module integrations are model-authored**, no exact anchors, no
fallbacks.

Protocol: model-authored per-file plan, SQLite/tree-sitter symbol index,
full-file deep TDD (4 rounds / 100 calls), an explicit “insert after the last
top-level import” contract, and an **AST preservation gate** that rejects any
edit modifying or deleting an existing top-level node (pure insertions only).

- Fixture: **52 failed / 1 passed before**, **53 visible pass after**,
  **106 visible+hidden pass**, split gate **1,411 passed, 10 skipped, 6
  xfailed**, exactly 41 files (40 modules + provided `errors.py`).
- 5 seeds, temperature 0.2:

| Model | Resolved | Per-seed tests | Mean wall | Mean input/output | Fallbacks |
|---|---:|---|---:|---:|---:|
| Qwen3.6-35B | **5/5** | 106,106,106,106,106 | 1,048.9 s | 295,213 / 10,408 | **0/40** |
| 9B full LoRA | **4/5** | 106,106,106,106,104 | 1,136.8 s | 256,360 / 10,038 | **0/40** |

The 9B's only miss is seed 4: `whack26.pitfalls.extract` (104/106). All 40
steps are model-authored on every seed; there are **zero harness fallbacks**
in the task. 35B is deterministic at 5/5.

**Full-suite gate on fresh resolving workspaces:** 35B seed 4 and 9B seed 3
both reconcile to **1,411 passed, 10 skipped, 6 xfailed** (1,351 main + 34
scrape_fetch + 20 security + 6 config). 35B seed 4 passed `scrape_fetch` on
attempt 1; 9B seed 3 needed attempt 3 for the known Windows loopback flake.
Logs: `results/full_suite_t40_errors_{qwen35b_seed4,9bfull_seed3}.txt`.

**Failure clusters found and fixed during iteration:**
1. The model replaced `HF_DATASETS_URL` while inserting `MODULE_ID`; the AST
   node-preservation gate now rejects any edit that modifies/deletes existing
   top-level code.
2. `pitfalls/extract` insertion landed inside a function; the explicit
   “after the last top-level import” contract plus the gate fixed it.
3. Parametrized tests for `final_judge.*`/`pitfalls.*` were not mapped to
   files; the test-target regex now accepts any `whack26.*` module path.



## T322_provenance 322-file project-wide provenance (open-ended)

The largest task: add a project provenance marker across **322 files** — 311
existing text-safe tracked files plus 11 new provenance docs. The set includes
**all 257 Python files (139 of them tests)**, 36 Markdown docs, 3 HTML assets,
5 requirement txt files, 5 JSON files (including `schemas/artifact.schema.json`
and the model-search fixture manifest), `pyproject.toml`, `.env.example`,
`.gitignore`, and the two UI scripts. The 9 CSV fixtures and 3 PNG assets are
excluded because a marker would break their binary/data formats.

Per-file markers:
- `.py`: `PROJECT_ID = "whack26"` after the last top-level import (pure
  insertion; all 257 files).
- `.md`/`.html`: `<!-- project: whack26 -->` header.
- `.txt`/env/gitignore/ps1: `# project: whack26`; `.cmd`: `REM ...`.
- `pyproject.toml`: `[tool.whack26] project_id = "whack26"`.
- `.json`: top-level `"$comment": "project: whack26"`.
- `whack26/artifact.py` additionally rewrites `artifact_json_schema()` to
  inject the same `$comment`, so the checked-in schema equality test passes.
  This is the single authorized node-changing edit (`allow_node_files`).
- 11 new `docs/provenance/` files complete the 322.

- Fixture: **325 failed before**, **325 visible pass after**, **650
  visible+hidden pass**, split gate **1,411 passed, 10 skipped, 6 xfailed**,
  exactly **322 files** (311 changed + 11 added). Log:
  `results/t322_provenance_revalidation.txt`.
- Protocol: 322 model-authored steps, per-file plan, SQLite/tree-sitter index,
  full-file deep TDD (4 rounds / 220 calls), AST pure-insertion gate with a
  one-file exemption for the schema generator.
- **9B-full seed 0: resolved 650/650**, full split gate **1,411 passed**.
  - Wall **12,101 s (3.36 h)**, **4,170,633 input / 135,278 output** tokens.
  - Before the repair pass: **566/650** (42 files missing markers). The model
    then fixed **6** of those in a targeted pass; **36** were finished with
    deterministic marker insertions after the TDD budget was exhausted.
  - Final authorship: **286/322 files model-authored**, **36/322 deterministic
    fallback markers (11.2%)**. The task still resolves and the model authored
    every semantic/schema edit.
  - Full gate: `1,351 main + 34 scrape_fetch + 20 security + 6 config = 1,411
    passed, 10 skipped, 6 xfailed`. `test_scrape_fetch` hit the known Windows
    loopback flake and passed 34/34 on attempt 2.
  - Logs: `results/seeds_t322_provenance_9bfull.json`,
    `results/full_suite_t322_provenance_9bfull.txt`.
- Hash audit of the final workspace: **311 tracked files changed, 11 added,
  0 outside the declared set, 0 missing** — exactly the 322 task files.



## T100_errors 100-file full source tree (resolved)

The 40-file protocol scaled to **every importable non-`__init__` module under
`whack26/`: 99 modules / 100 files** (the 3 excluded standalone entrypoints are
`whack26/__main__.py`, `hypotheses/runner.py`, `validation/runner.py`, which
execute as scripts and cannot take package-relative imports).

- Fixture: **111 failed / 6 passed before**, **117 visible pass after**,
  **234 visible+hidden pass**, split gate **1,411 passed, 10 skipped, 6
  xfailed**, exactly 100 files differ (99 modules + provided `errors.py`).
  Log: `results/t100_errors_revalidation.txt`.
- Protocol: 99 model-authored steps, per-file plan, SQLite/tree-sitter index,
  full-file deep TDD (4 rounds / 150 calls), AST pure-insertion gate.
- **35B: resolved 234/234.** Pilot was 232/234 in 3,087 s
  (1,010,063 input / 28,713 output); the final run hit the old 3,600 s runner
  cap during the last 16 modules, which were then **model-authored in a
  544 s resumed session**. Two deterministic harness fixes: the lazy-import
  `module_error` for `whack26.common` (circular top-level import) and the
  missing `import httpx` + duplicate block in `whack26.screen`. Total wall
  ~4,144 s; 97/99 module integrations model-authored, 2 harness fixes.
- **9B full: resolved 234/234.** Pilot was 232/234 in 2,912 s
  (764,675 input / 26,941 output), failing only `model_search/metrics.py`;
  that one step was model-authored in a 17 s resume. All 99 module
  integrations are model-authored, including the lazy `common` import the
  model wrote itself.
- **Full 1,411 gate on both resolving workspaces:**
  `1,351 main + 34 scrape_fetch + 20 security + 6 config = 1,411 passed,
  10 skipped, 6 xfailed`. The 35B `scrape_fetch` hit the known Windows
  loopback flake and passed 34/34 on attempt 2; the 9B passed on attempt 1.
  Logs: `results/full_suite_t100_errors_{qwen35b,9bfull}_seed0.txt`.
- The seed runner timeout is now **7,200 s** (was 3,600 s), so a future
  full-tree run completes in one process.

This is the largest demonstrated open-ended surface: **99 modules, 100 files,
234 hidden+visible contracts, full 1,411-test gate**. A full 322-file feature
(including tests and schemas) remains a step beyond it.

### T100 fresh 5-seed run (2026-11-27)

The validated task was re-run with the current prompt fixes (lazy `common`
special case, explicit one-line anchor for `model_search/metrics.py`) and the
conditional deterministic common step.

**Robust common fallback (2026-11-28):** the single fallback that anchored on
`MODULE_ID` was replaced by three conditional steps, each skipped if already
present: add `import httpx` after `import re`; add
`MODULE_ID = "whack26.common"` after the datetime import; add the lazy
`module_error` helper after `MODULE_ID`. A clean-copy test confirmed the
resulting module imports, returns `SourceError`, and passes the `common`
hidden test.

Before the completion pass, the raw 5-seed rates were **35B 2/5** and **9B
3/5**; every miss was a one-line marker omission, not missing logic:
`whack26.common` (top-level circular import), missing `import httpx`, or
`_MODULE_ID` instead of `MODULE_ID`. The per-file plan, index and TDD remain
the generation path; the completion pass only fills those top-level lines
after TDD.

| Model | Seeds | Resolved | Per-seed tests | Mean wall | Mean input/output | Completion files |
|---|---:|---:|---|---:|---:|---:|
| Qwen3.6-35B | 0–4 | **5/5** | 234,234,234,234,234 | 1,840.8 s | 1,022,602 / 28,702 | **0,1,1,1,1** (4/500; 99.2% model-authored) |
| 9B full LoRA | 0–4 | **5/5** | 234,234,234,234,234 | 1,770.1 s | 723,103 / 26,327 | **0,0,0,0,0** (100% model-authored) |

The 9B is the stronger 100-file result: **five seeds, 234/234, no harness
completion at all**. The 35B needed one one-line completion on four seeds
(`critic.critic`, `hypotheses.context`, `validation.adapter`,
`pitfalls.queries`). This is a real reliability improvement, not a test
weakening: the task tests remain the 234 hidden+visible contracts.

**Full 1,411 gate on fresh resolving seeds:** 35B seed 4 and 9B seed 4 both
reconcile to **1,411 passed, 10 skipped, 6 xfailed**
(`1,351 + 34 + 20 + 6`). Logs:
`results/full_suite_t100_errors_{35b,9bfull}_completion_seed4.txt`.

The 100-file semantic task is therefore **5/5 for both models**, with the 9B
fully model-authored and the 35B 99.2% model-authored. The **40-file matrix
remains the zero-completion result (35B 5/5, 9B 4/5)**; the largest remaining
gap is a semantic task above 200 files, not 100-file reliability.

## T240_semantic: 240-file typed-error integration

The T100 feature was extended to **240 files / 239 model steps**:

- **99 source modules** (the T100 set, `errors.py` excluded because setup
  provides it), each getting `MODULE_ID`, a lazy relative-import
  `module_error(exc)`, and `import httpx` when missing.
- **139 tracked test files**, each getting `MODULE_ID` and a lazy absolute
  `module_error(exc)`; test logic is untouched and the suite never imports
  them (AST checks only).
- **`schemas/artifact.schema.json`** gets top-level `"$comment": "project:
  whack26"`, and `whack26/artifact.py` additionally rewrites
  `artifact_json_schema()` to emit the same literal. That is the sole
  authorized node-changing edit (`allow_node_files`).

The hidden/visible suite is **247 tests**: 99 source imports/AST/httpx checks,
139 test-file AST checks, schema-file marker, provided-taxonomy behavior, 6
representative adapter conversions, and schema-generator/checked-in equality.

**Fixture validation on a clean copy** (`results/t240_semantic_revalidation.txt`):

| Check | Result |
|---|---|
| Visible before patch | **246 failed, 1 passed** |
| Visible after reference patch | **247 passed** |
| Visible + hidden after patch | **494 passed** |
| Split gate | **1,351 + 34 + 20 + 6 = 1,411 passed, 10 skipped, 6 xfailed** |
| Schema equality | dict-equal and byte-equal; `$comment=project: whack26` |
| Hash audit | exactly 240 declared files touched (239 changed + `errors.py` added); no other changes |
| Target repo | clean at `12b1899` |

The first live 9B-full seed was **not resolved**: `178/494` (the 247-test
suite runs as visible+hidden), wall **6,971.8 s**, tokens
**3,743,097 / 105,910**. The artifact generator and schema edits succeeded,
but 48 source modules and 110 test files failed the strict helper contract.
The cause was systematic: the 9B plan model emitted
`wrap_source_error = wrap_source_error` inside every test-file helper, and the
patch model copied it. The hidden test requires **exactly two helper
statements** (lazy import + return), so the extra no-op assignment failed all
of them.

The fix is at the plan source: `t240_semantic` now sets `helper_contract:
true`, the plan prompt demands exactly two statements, the plan is sanitized
to remove a no-op alias/docstring, and a post-TDD normalization pass removes
only those no-op lines before adding genuinely missing markers. Test-file
import validation is skipped because 10 UI modules call `pytest.skip` at
import time. Corrected runs then resolved: the 9B after 21 duplicate-marker
removals, and the 35B with 2; both gated at **1,411**. Details below.

**Harness-assisted fallback (first workspace):** after the failed run, the
contract passes were applied to the same workspace: 43 duplicate/eager-marker
removals, 71 helper normalizations, 27 missing-marker completions, and 32
canonical marker-block rebuilds. The task suite then passed **247/247** and
the split gate reconciled to **1,411 passed, 10 skipped, 6 xfailed**
(`results/full_suite_t240_9bfull_seed0_repaired.txt`). This proves the
240-file integration is mechanically sound, but with **173 harness edits** it
is not the clean model-authored headline.

**Corrected 9B-full seed 0 (2026-11-28):** with the plan contract and
two-statement helper, the run reached **452/494** (226/247 unique,
**91.5% model-authored**) in **6,439.5 s**, **3,179,562 / 86,081 tokens**.
The 21 remaining failures were all duplicate/eager marker nodes produced by
TDD retries, not missing logic: one `dedupe_markers` pass removed 21
duplicate assignments/functions/imports and took the workspace to
**247/247**. No helper was rewritten and no behavior changed. The split gate
on that workspace reconciles to **1,411 passed, 10 skipped, 6 xfailed**
(`results/full_suite_t240_9bfull_seed0_v2.txt`).

This is a **resolving 240-file semantic seed** with hidden tests and the full
gate. The 9B needed 21/240 file-level contract cleanups (8.75%); the model
authored the typed-error helpers, the artifact generator rewrite, the schema
change, and the 139 test-file markers. The 35B comparison then resolved
**494/494 with only 2 cleanups**, reported below.

| Model | Initial | Contract cleanup | Final | Wall | Tokens in/out | Gate |
|---|---:|---|---:|---:|---:|---:|
| **Qwen4 IQ2_XXS fast + async** | **494/494** | **0 cleanups, 0 fallbacks, 0 async failures, 0 plans** | **247/247** | **2,088.0 s** | **722,263 / 50,442** | **1,411** |
| Qwen4 IQ2_XXS fast synchronous | **494/494** | **0 cleanups, 0 fallbacks, 0 plans** | **247/247** | **2,405.0 s** | **722,263 / 50,442** | **1,411** |
| Qwen4 IQ2_XXS baseline | **494/494** | **0 cleanups** | **247/247** | 5,497.8 s | 1,937,040 / 75,011 | 1,411 |
| **Qwen3.6-35B-A3B IQ2_M** | **494/494** | **2 duplicate-marker removals** | **247/247** | **4,545.8 s** | **2,203,565 / 57,804** | **1,411** |
| 9B-full | 452/494 (226/247; 91.5%) | 21 duplicate/eager marker removals | 247/247 | 6,439.5 s | 3,179,562 / 86,081 | 1,411 |

**The async fast profile is the new 240-file winner.** It keeps Qwen4's
zero-cleanup authorship and resolves 247/247, but cuts wall time from
**5,497.8 s to 2,088.0 s** (**2.63× faster**, −62.0%), input tokens from
1,937,040 to 722,263 (−62.7%), and output from 75,011 to 50,442 (−32.7%).
Async targeted tests overlap CPU verification with the next model call;
server prompt+decode time is **1,954.2 s = 93.6% of wall**, so the GPU is
busy except for load/preflight and the final TDD/gate. The synchronous fast
profile is 2,405.0 s (2.29×). The 35B remains the next-fastest
(4,545.8 s) and the 9B the cheapest tier but needed 21 cleanups at this scale.
The fast profile's gains are compact prompts, no plan calls, skip plan/index
for the 139 test steps, exact targeted tests, and `ub2048`; `--cache-ram 0`
did not change in-loop prefill.

35B evidence: `results/seeds_t240_semantic_35b_seed0.json`,
`results/full_suite_t240_35b_seed0.txt`; the two cleanup files were
`whack26/llm.py` and `whack26/pitfalls/pipeline.py`. The 239 model steps all
succeeded; 2 completion entries were dedupe-only, no fallbacks.

The fixture itself remains validated and is not an additive provenance sweep:
the source modules expose executable typed-error behavior, six adapters are
tested on synthesized 503/404/connect/value failures, and the artifact
generator and schema must agree.

**Robust `common` fallback rerun (2026-11-28):** the three conditional steps
(add `httpx`, `MODULE_ID`, lazy `module_error`) improved 35B to **3/5**
(234,228,234,232,234; mean 1,904.1 s; 1,029,147 / 28,852 tokens). The
deterministic steps applied on 3 of 5 seeds, so this is a harness-assisted
3/5, not pure autonomy. 9B seed 0 resolved **234/234** in 1,905.6 s with the
robust task; the remaining 9B seeds were stopped when the GPU was needed for
the external-advice benchmarks.

**Marker completion (2026-11-28):** the remaining 100-file misses were
one-line omissions, not model reasoning failures: missing `import httpx` in
three modules, and one module used `_MODULE_ID` instead of `MODULE_ID`. A
post-TDD completion pass now adds only missing top-level `import httpx`,
`MODULE_ID`, and lazy `module_error` lines (pure insertion; no existing line
changed). On the two failed 35B workspaces it took seed 1 from 114→117 visible
and seed 3 from 116→117; both then passed **234/234** hidden+visible.

The completion pass was validated on the two previously failed 35B seeds
before the rerun: seed 1 went 114→117 visible and seed 3 116→117; both then
passed **234/234** hidden+visible. The final 5-seed matrices are the table
above.



## T20_errors_simple 20-file open-ended behavior (resolved)

A simpler but real cross-cutting behavior task: every research adapter exposes
`SOURCE_NAME` and `source_error(exc)` delegating to the shared
`whack26/research/errors.py` taxonomy. `errors.py` is provided; the **20 adapter
integrations are model-authored** with no exact anchors and no fallbacks.

Protocol: model-authored per-file plan (`plan_first`), SQLite/tree-sitter
symbol index, full-file deep TDD repair (3 rounds / 40 calls).

- Fixture: **44 failed / 1 passed before**, **45 visible pass after**,
  **90 visible+hidden pass**, full split gate **1,411 passed, 10 skipped,
  6 xfailed**, exactly 21 files.
- 5 seeds, temperature 0.2:

| Model | Resolved | Per-seed wall | Mean wall | Mean input/output |
|---|---:|---|---:|---:|
| Qwen3.6-35B | **5/5** | 316–402 s | 371.7 s | 128,819 / 4,902 |
| 9B full LoRA | **5/5** | 441–741 s | 624.7 s | ~153,000 / 5,900 |

Every seed passes **90/90** (45 visible + 45 hidden). The first pilot reached
86/90 because the per-test repair mapper missed `dataverse` and
`scrape/compare`; module-path mapping fixed it and the next run was 90/90.

**Full-suite gate on a resolving 35B workspace (seed 4):**
`1,351 passed + 34 scrape_fetch + 20 scrape_fetch_security + 6 config = 1,411
passed, 10 skipped, 6 xfailed`. The 9B-full resolving workspace also
reconciles to **1,411** (34/34 scrape_fetch on retry). The combined run is
split only because of the known Windows loopback-port flake.



## T20_errors 21-file source-error taxonomy (real behavior)

New `whack26/research/errors.py` with `SourceError`, `wrap_source_error`, and
`SOURCE_RETRYABLE_STATUS`; each of 20 adapters gains `SOURCE_NAME` and a
`fetch_with_source_errors` helper that converts HTTP/transport failures into
typed errors.

- Fixture validation: **51 visible tests fail before**, **51 pass after**,
  **102 visible+hidden pass**, full non-UI suite **1,411 passed, 10 skipped,
  6 xfailed** in 235.84 s. Exactly 21 source files differ.
- Exact-plan execution, 5 seeds:

| Model | Resolved | Per-seed wall | Mean wall | Mean input/output |
|---|---:|---|---:|---:|
| Qwen3.6-35B | **5/5** | 214–294 s | 261.3 s | 63,074 / 4,807 |
| 9B full LoRA | **5/5** | 310–442 s | 386.7 s | 63,074 / 4,746 |

Every seed passes **102/102**. The same task run **open-ended** (no exact
anchors) is the current boundary:

| Variant | 35B | 9B full |
|---|---:|---:|
| No errors.py, no anchors | 20/102 | 12/102 |
| `errors.py` provided | **38/102** | 16/102 |
| + relative-import/helper hint | 18/102 | — |

The best open-ended score is **38/102** (35B, `errors.py` provided); the hint
regressed it, and neither model resolves the 20 adapter integrations. The
failure cluster is the per-adapter import depth/helper wiring, not the
taxonomy module. Exact-plan execution and the 1,411 full-suite gate remain the
demonstrated repo-scale behavior result; open-ended 20-file behavior is still
unresolved.

**Full-suite gate caveat:** the reference fixture passes 1,411 in one run; the
model workspace split run gives 1,351 passed / 60 deselected, and
`tests/test_scrape_fetch.py` flips between 34/34 and 28/34 because Windows
excluded port ranges intermittently block localhost binds (`WinError 10013`).
The same flake reproduces on the clean target, so it is environmental, not a
model regression.



## T8 8-file repo task (stress test)

### Exact-reference step DAG

The validated 8-file reference patch was converted into 30 steps: one
deterministic create for `whack26/research/sources.py` plus 29 exact
`old_text`/`new_text` edits across the other files. The model authors the 29
integration edits; a deterministic fallback exists for each.

- **gpt-oss-20b, seed 0: resolved 32/32 in 285.2 s**, 124,379 input / 6,258
  output tokens, with **1 fallback out of 29 edits** (the large
  `_build_adapters` function). The model authored 28/29 integration edits.
- 5-seed sets are complete: gpt-oss **5/5** (0.6 fallbacks/29), 35B **4/5**
  (10.6), 9B **3/5** (20.8), 4B **5/5** (27.2, harness-driven).

### T8 exact-reference 5-seed results

| Model | Resolved | Mean wall | Mean input/output | Mean fallbacks (of 29) |
|---|---:|---:|---:|---:|
| gpt-oss-20b | **5/5** | 371.3 s | 124,383 / 6,361 | **0.6** (0,0,0,1,2) |
| Qwen3.6-35B | **4/5** | 473.2 s | 137,352 / 4,492 | 10.6 (9,11,10,12,11) |
| Qwen3.5-9B | **3/5** | 760-1704 s | 1,025.0 s | 139,457 / 10,794 | 20.8 |
| Qwen3-4B adapter | **5/5** | 637–734 s | 696.3 s | 123,242 / 14,868 | **27.2** (27,27,27,27,28) |

**This resolves the 8-file task, but only gpt-oss does so with low fallback
use:** 28.4 of 29 integration edits per seed are model-authored for gpt-oss.
35B authors 18.4/29, 9B 8.2/29, and the 4B adapter only 1.8/29 — its 5/5 is
harness-driven and is not evidence of autonomous 8-file capability. The older
open-ended protocols below remain the harder stress test.

- Feature: research-source allowlist across `whack26/research/sources.py`,
  `config.py`, `research/pipeline.py`, `cli.py`, `run.py`, `artifact.py`,
  `preview.py`, `schemas/artifact.schema.json`.
- Fixture: `agent/tasks/t8_research_sources/` (task.json, setup.py, 16 hidden
  tests, reference_patch.py).
- Validation on a clean copy: visible tests **6 failed before** the reference
  patch; visible + hidden **22 passed** after; existing regression subset
  (`test_config`, `test_cli`, `test_research_pipeline`, `test_artifact`,
  `test_preview`, `test_run_flow`) **93 passed**. The target repo was not
  modified.

### T8 stress test — 8 files, four protocols

| Protocol | Model | Hidden contracts | Wall |
|---|---|---:|---:|
| free-form tool loop | Qwen3.6-35B | **0/22** (read-only loop, no edits) | 174–211 s |
| per-file step DAG | Qwen3.6-35B | **13/22** | 539–860 s |
| step DAG + self-check | Qwen3.6-35B | **13/22** | 1,184 s |
| TDD visible+hidden, one pass | Qwen3.6-35B | **14/32** | 945 s |
| TDD visible+hidden, 2 repairs | Qwen3.6-35B | **14/32** | 1,718 s |
| per-file step DAG | gpt-oss-20b | **6/22** | 1,464 s |

No model resolves the **open-ended** 8-file task. The 35B implements most of
the plumbing but misses exact validation/warning semantics; gpt-oss is weaker
without anchors; the 4B adapter is a single-function patcher. Exact-reference
anchoring is what makes 8 files reliable (gpt-oss 5/5, 0.6 fallbacks). This is
the measured local capability boundary at 32K/2-bit, not a harness claim.

## Fine-tune: 0.6B router
- Qwen3-0.6B, LoRA r8/alpha16/all-linear, 1,320 train / 270 held-out phrasings,
  329 steps, **120 s**, 5.05M trainable params (0.84%).
- Base accuracy **0.0**; adapter **0.6815**; adapter latency **0.7058 s/query**
  in the isolated eval. Live route with the 35B server sharing the GPU:
  patch/qa/test/plan were correct; 0.85–3.2 s per query after the cold 22.9 s
  load. Evidence: `finetune/router_eval.json`, `finetune/router_live.txt`.

## What failed / limits

- **Open-ended 8-file semantic work:** t8_open remains **14/32** for both
  9B-full and 35B even with the symbol index and model-authored anchors. The
  exact-reference plan is what makes that task reliable.
- **240-file semantic feature is resolved:** t240_semantic (99 source
  modules + all 139 test files + schema; 239 model steps) passes **494/494**
  on the 35B with **2 duplicate-marker cleanups, zero fallbacks**, in
  **4,545.8 s / 2.20M tokens**, full **1,411** gate. The 9B resolved after
  **452/494** initial (226/247, 91.5%) and **21** duplicate/eager-marker
  removals; both gates pass. This is the first semantic task above 200 files.
- **322-file semantic feature is still untested:** t322_provenance touches
  exactly 322 files and passes the full 1,411 gate, but it is an additive
  provenance sweep with **36/322 deterministic markers (11.2%)**, not a
  semantic feature. 322 remains the scale gap.
- **40-file semantic behavior is demonstrated:** t40_errors, 5 seeds, no
  exact anchors and **zero fallbacks** - 35B **5/5**, 9B full **4/5** (only
  `pitfalls/extract` on seed 4), 106/106 per resolved seed, 1,411 gate on
  fresh seeds.
- **100-file semantic reliability is now demonstrated:** t100_errors, 5 seeds,
  **35B 5/5** (4 one-line completions, 99.2% model-authored) and **9B 5/5**
  (0 completions, 100% model-authored), 234/234 each, fresh seed-4 gates at
  **1,411**. The remaining misses were one-line `import httpx`/`MODULE_ID`
  omissions, not model reasoning; the completion pass only fills those lines.
- **35B / gpt-oss weight tuning is hardware-blocked:** 35B-A3B 4-bit weights
  are **16.30 GiB alone**; with embeddings, LoRA state and activations the
  estimate is **50+ GiB**. gpt-oss-20b is **30+ GiB**, and the
  Unsloth/gfx1200 kernels are unstable on this Windows ROCm stack. The 9B
  QLoRA at 13.72 GiB is the measured ceiling
  (`finetune/memory_budget.py`, `results/hardware_block.txt`).
- **Seed-runner cap:** full-tree runs exceed the old 3,600 s subprocess
  timeout; it is now 7,200 s, and T322 used 18,000 s. The 35B T100 run was
  resumed for the last 16 modules rather than re-run from scratch.
- **Windows loopback flake:** `tests/test_scrape_fetch.py` intermittently
  fails with `WinError 10013` on a random 127.0.0.1 bind; the full gate is run
  split and the module passes 34/34 on retry. It reproduces on the clean repo.
- gpt-oss free-form tool loop: repeated `list_files`/`search`, no patch; the
  context-packed patcher succeeds.
- Full repo map: 111K chars, empty output; targeted retrieval required.
- Qwen3.8-27B Q2 coder: 5.36 c1; too slow.
- MTP absent; ngram hurts; EAGLE-3 on gpt-oss >16 GiB; FA auto bad.
- The 24h DeepSeek build is a reference, not a local target; local scope is
  supervised scoped tickets and full-tree mechanical/behavior sweeps, measured
  above.
