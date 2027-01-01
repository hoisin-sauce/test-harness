# STQ-Trellis port (Phase 2) — status

> **Status:** historical research/port status note, not onboarding or current
> operating rules. Start with `docs/ONBOARDING.md`, `AGENTS.md`, and
> `docs/CODE_QUALITY.md`. Any harness/code change must follow those standards
> (generic-only core, compatibility preservation, regression tests, no new
> broad exception handlers, green CPU/purity/ratchet/task-lint gates; `gpuq`
> for live GPU/model runs).

Goal (session objective): DFlash2 and STQ each — and combined — must beat the
baseline with faster model-run times, then notify the other agents. Nothing
already used by the harness is removed or modified; all work is additive.

## What STQ is

Basalt's own weight format for Qwen4-35B-A3B: **STQ-Trellis packs** —
Hadamard-128-rotated EXL3-style trellis coding (16x16 tail-biting tiles,
PAIR1 codebook: two fp16 weights per 16-bit codeword) with per-expert
mixed-bitrate allocation (1.5-4.0 bpw). Not implemented anywhere in
llama.cpp upstream or our other kernel trees. Reference implementation is
MIT: `buildchain/basalt-reference` (kept pristine, read-only).

## Verified so far (all CPU-only, no GPU work)

1. **Reference decoder runs here**: `tools/convert/test_stq_pack.py` +
   `test_exl3.py` pass in `.venv314` (22 passed, 11 subtests).
2. **Format pinned from the engine, not guesswork**:
   - v8 `experts.layout` semantics: `include/basalt/kernels/cpu/expert_layout.hpp`
     (layer line + per-expert lines, running-sum offsets from layer offset).
   - Blob anatomy: `[gate trellis | up trellis | down trellis | suh_g | svh_g |
     suh_u | svh_u | suh_d | svh_d]`, f16 scale tail = 3*(ne+nf), pair-major
     tiles `[OT/2][IT][2][n]` — confirmed against
     `include/basalt/kernels/cpu/exl3_cpu.cpp` and `tools/convert/stq_pack.py`.
   - PAIR1 type ids: 192+(n-24)/2 for n=24..64, 213+(n-16)/2 for n=16..22.
3. **Our converter** `tools/basalt_stq_to_gguf.py` (in whack-arch/tools):
   fp32 vectorized decode (12 threads), streaming single-pass GGUF v3 writer,
   template-based output. `--self-test` is green:
   - decode vs `stq.py` float64 oracle: worst NMSE 8.5e-14, cosine 1.0000000
     at rates n=16..64 (synthetic blobs, full-rate sweep).
   - KV round-trip of the template GGUF (UD-IQ2_XXS): 73 fields, 0 mismatches.
   - Throughput: 16.6 s per layer (256 experts, 2048x512) -> ~11-12 min for
     all 41 layers.
4. **Template geometry** (UD-IQ2_XXS, arch `qwen4exp`): 41 blocks (40 + nextn),
   256 experts, n_embd 2048, expert n_ff 512; expert tensors
   `blk.N.ffn_{gate,up}_exps` ne=[2048,512,256] (IQ2_XXS),
   `blk.N.ffn_down_exps` ne=[512,2048,256] (IQ2_XS). Non-expert tensors are
   copied bit-identically; only the three `*_exps` tensors change.

## Test data

- DFlash2 drafter GGUF for Qwen4-35B: downloaded + SHA256-verified
  (`models/qwen4-35b-a3b-iq2xxs/DFlash2/Qwen4-35B-A3B-DFlash2-Q8_0.gguf`).
- STQ pack `Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt` (22.80 GiB,
  florian862-art, community v3 lineup) downloaded in 7.8 min at 52 MB/s with
  `tools/hf_parallel_download.py` (12 ranged streams), size-verified; the
  `meta`, `experts.layout` and `experts` section SHA-256s verify on open.
- Pack meta: `stq pair1 (v8 per-expert)`, 40x256 experts, 7.6465 GiB experts,
  avg 2.0 bpw, per-expert rates n28..n36, codebook `pair1-w16-v1` (digest
  c089b4eb matches the shipped tables), tile_order pair_major. Geometry comes
  from `meta.gguf_kv`; the MTP block's experts are q2_0 outside the v8
  section, so the converter template-copies template layer 40.
- wikitext-2-raw test set: `models/eval/wikitext-2-raw/wiki.test.raw`.

## Real-pack decode validation (2026-12-23)

`--check-expert` on four real blobs (layers 0/20/39, rates n32/n34/n28)
against the stq.py float64 oracle: NMSE 8.5e-14..9.1e-14, cosine
1.0000003..1.0000008 on gate/up/down. The fp32 vectorized decoder is
faithful to the reference on real pack data, not only synthetic blobs.

## Phase 1 (DFlash2/MTP aggregate decode) status

- Fork `llama.cpp-basalt` branch `kernel/basalt-aggregate-decode` @ 2fa9c24
  built into `buildchain/build-hip-basalt-bundle` (clang-24 + MMQ + b13077
  runtime); sees the RX 9060 XT.
- **DFlash2 functional on this build** (CPU smoke, `-ngl 0`):
  `--spec-type draft-dflash2 --spec-draft-n-max 7 -md <drafter>` loads,
  generates, and reports `draft_n 12, draft_n_accepted 4` on an 8-token
  reply (`buildchain/stq_bench/dflash2_cpu_smoke.log`).
- `tools/bench_basalt_aggregate.py`: builds x arms {nospec, mtp7, dflash27},
  7.8K shared primed prefix, 6 agents, 512-token generations, q8 KV, 2 reps.
  Two queue slots were burned on a wrong relative script path (fixed with an
  absolute path); the validated submission is `job-720b057c` (exclusive
  GPU, queued behind other agents' jobs). The combined DFlash2+STQ arm is
  the same script with `HARNESS_MODEL` pointed at the STQ-converted GGUF.

## First measured numbers (job-238987e9, partial — spec arms broken, now fixed)

Aggregate decode, 6 agents x 512 tokens on a shared 7.8K primed prefix,
q8_0 KV, ctx 262144, np 10 (2 reps):

| build | arm | aggregate decode tok/s | mean per-agent tok/s |
|---|---|---:|---:|
| basalt fork (2fa9c24 bundle) | nospec | **128.54 / 137.25** | 21.6 / 23.3 |
| kvc-opt production build | nospec | 79.63 / 80.43 | 13.3 / 13.5 |

The kernel/basalt-aggregate-decode build alone is **+61..71% aggregate
decode** over the production build before any drafting. The MTP-7 and
DFlash2-7 arms failed on an infra bug: `HARNESS_SERVER_ARGS` is parsed with
shlex, which ate the backslashes in the `-md` drafter path (`Z:ivy-...` in
the server log). Fixed with forward-slash paths (shlex-verified); rerun
queued. Also fixed in the same round: the acquire subprocess timeout (900 s
runner vs 3600 s wait) that let the job proceed unreserved.

## Race bug found and fixed (2026-12-23, late)

The conversion runs printed inf/NaN warnings mid-decode, but a full
single-threaded scan of **all 10,240 experts** (`nonfinite_scan.json`) found
**zero non-finite scales or weights** (worst |W| 1.894). Root cause: the
worker pool shared one `ExpertSectionReader` file handle — 12 threads doing
seek+read on the same handle handed each other wrong offsets, feeding
garbage blobs to the decoder. Fixed with a read lock plus a per-expert
finiteness guard that aborts loudly instead of silently quantizing garbage.
Any intermediate GGUF written before this fix is contaminated and must not
be used. The layer-decode cache bug (3x re-decode per layer) is also fixed
(per-layer write counter).

## Commit-exhaustion root cause (2026-12-23, night)

The 272 MiB allocation failures that killed three conversion attempts were
NOT system pressure: the template GGUF groups tensors by kind (all gates,
then all ups, then all downs), so the decode-on-demand cache grew to ~40
decoded layers (~32 GiB commit) before the first up tensor was written.
Fixed by reordering the OUTPUT plan so each layer's gate/up/down tensors are
adjacent (GGUF readers look tensors up by name; output order is free).
The converter now holds one decoded layer (~0.8 GiB) at a time. Also fixed:
the MemoryError retry ladder now covers the array allocations themselves.

## Full matrix, production KV config (job-51a3b6a6, per-sequence KV)

Aggregate decode, 6 agents x 512 tokens on a shared 7.8K primed prefix,
q8_0 KV, ctx 262144, np 10. Draft acceptance in parentheses. rep1 is the
cleaner comparison (rep0 of the nospec arms ran next to another agent's job).

| build | nospec | MTP-7 | DFlash2-7 |
|---|---:|---:|---:|
| basalt fork | 55.4 / **85.3** | 82.7 / **90.0** (84.2%) | 57.6 / 66.7 (37%) |
| kvc-opt production | 124.9 / **130.6** | 74.6 / 88.8 (78.7%) | 58.2 / 62.0 (36%) |

Conclusions:
1. **MTP and DFlash2 are functional on the branch.** The earlier 0.0000
   acceptance was the bench's `HARNESS_KV_UNIFIED=1` (inherited from an old
   experiment): no acceptance run in the harness's history used unified KV;
   under production per-sequence KV acceptance is 84% (MTP) / 37% (DFlash2-7,
   chat-class prompts).
2. Within-build on the basalt fork, **MTP-7 is a +5.5% aggregate win** while
   it is -32% on the production build; DFlash2-7 at depth 7 is -22..-52%
   everywhere (the drafter's own card says depth 3 is right for chat).
3. Cross-build nospec numbers flipped between KV modes (basalt 204 vs
   baseline 79 unified; baseline 130 vs basalt 85 per-seq) — the kvc tree's
   kernels target per-sequence KV. Contention from other agents' jobs makes
   rep0 unreliable; the depth sweep reruns with 3 reps on the basalt build.

Draft depth sweep queued (`job-28ef0a72`): arms nospec, mtp3/5/7,
dflash23/5/7, 3 reps, basalt build, per-seq KV.

## After the machine restart (2026-12-23 ~23:50)

The host restarted mid-run. Survived: the complete 44.99 GiB fp16 intermediate
(with the split.count=1 patch persisted), the depth-sweep partial JSON
(10 rows: nospec, mtp3, mtp5 done), and radix_blocktable errors. Lost: the
quantize run (0-byte output, relaunched) and three GPU jobs (requeued).
Root cause of the two `server failed to start` rows: ta.start() has a
hard-coded 600 s start wait; slow 12 GiB loads under contention exceeded it.
Knob-ified: HARNESS_START_TIMEOUT (default 600, bench opts into 1800).

## Partial depth sweep (before the restart; noisy, 1 rep rows visible)

| arm | aggregate decode tok/s (3 reps) | acceptance |
|---|---|---|
| nospec | 72.2 / 83.7 / 56.9 | - |
| mtp3 | 69.6 / 127.3 / 88.6 | 82-95% |
| mtp5 | **163.1 / 190.7 / 221.1** | 90-91% |

MTP-5 shows a large aggregate win (~2-3x nospec) with ~91% acceptance;
MTP-7 failed to start on the 600 s load timeout (fixed). Requeued full sweep
(nospec + mtp3/5/7 + dflash23/25/27, 2 reps), radix cacheram (both builds),
radix blocktable (baseline build).

## Remaining for STQ (in order)

1. Pack lands -> `--check-expert` on real blobs (decode vs float64 oracle).
2. Full conversion to fp16 GGUF (~65 GB), then `llama-quantize` to the
   serving quant (IQ2_XXS-class footprint, plus a 3-bpw arm from the same
   pipeline).
3. Validate quality vs the IQ2_XXS baseline (perplexity/KLD, same prompts)
   and speed on the card (single + aggregate decode).
4. Combined arm: STQ-converted model + DFlash2 + MTP on the fork build.
  
## Policy change + requeues (2026-12-24 ~00:50)

- gpuq disabled `--deferred-gpu`: jobs must queue for a GPU before their
  process starts; `gpuq yield`/`acquire` inside the job for CPU phases (the
  bench script already yields before every server load and acquires after).
- Old deferred submissions were cancelled by the policy. Requeued compliant:
  job-58a72bdb = basalt-prod-config-matrix (e2e base_env mirror: unified KV,
  ctk q8_0, ctv q5_1, MTP-8, ctx 131072, np 10, request queue, KVC_ATTN=1,
  arms nospec/mtp8/dflash27, 2 reps, both builds);
  job-156ad034 = basalt-draft-depth-sweep (nospec, mtp3/5/7,
  dflash23/25/27, 2 reps, basalt build).
- STQ quantize relaunched detached via launch_quantize_detached.py (PID 6728,
  DETACHED_PROCESS so shell/session restarts cannot kill it); log shows
  tensor [56/912] blk.2.ffn_down_exps.weight converting to iq2_xs, all
  non-experts passing through unchanged.

## Harness conditions where the model generated >60 tok/s (2026-12-24 ~07:20)

Reviewed production-harness records (`docs/plans/RESULTS.md`, `docs/plans/MODELS.md`,
`docs/plans/HARNESS_HARDENING_PLAN.md`, `buildchain/harness_agents_bench*`,
`buildchain/quant_*`, `buildchain/agents_config_probe`, and
`tools/longscope_twoagent.py`) to separate benchmark artefacts from real
harness conditions:

- **Baseline agreement:** real 2,969-token code prompt MTP off = 59.4 tok/s
  (docs/plans/RESULTS.md, b13077 Windows ROCm, 32K q8 KV, `--ple` PLE shard); our current
  real-T20 no-spec bench = 58.9-60.7 tok/s. So our no-spec baseline is not
  artificially low; the higher numbers come from other conditions.
- **Built-in MTP, not external `-md`:** production harness server command uses
  `--spec-type draft-mtp --spec-draft-n-max 8` with NO `-md` draft file;
  `common_speculative_init_result` creates the MTP draft context against the
  target model (`ctx_dft = llama_init_from_model(model_tgt, cparams)` with
  `ctx_type=MTP` and `ctx_other=ctx_tgt`). Real code prompt: **73.9 tok/s**
  with MTP depth 3 (86% acceptance, 1.24-1.28x vs 59.4 no-MTP); repetitive
  prompt: **119.5 tok/s** (100% acceptance). Our recent bench passed external
  `-md .../mtp-...Q4_K.gguf` which took the separate-model path and got
  36.9 tok/s (T20 real prompt) and 0% acceptance under unified KV.
- **Production kvc build patches absent from basalt fork:** harness default
  EXE is `build-hip-kvc-opt/bin/llama-server.exe` (bench families also used
  `build-hip-radix-bundle`), with `GGML_KVC_ATTN=1` unified KVC attention
  kernel, `-ctk q8_0 -ctv q5_1`, draft KV `--spec-draft-type-k q8_0
  --spec-draft-type-v q5_1`, `--spec-draft-n-ubatch 64`, and MTP
  `ctx_compute_share = ctx_tgt` / `LLAMA_MTP_SHARE_COMPUTE=1` aliasing target
  compute buffers. None of these exist in the basalt tree (no
  `GGML_KVC_ATTN`/`kvc_attn_server.cuh`, no `ctx_compute_share`).
- **High-throughput harness arms:** `harness_agents_bench_7k` (7,020-token
  synthetic shared prompt, decode 512, kv_unified=1, np=10, ctx=262144,
  throughput b=16384, built-in MTP depth 8): k=1 **92.0 / 108.87 tok/s**
  (draft acceptance 96-98%, mean len 8.5-8.8); k=6 agg 177-206; k=8 112-159;
  k=10 128-173. `harness_agents_bench` single_512 on a 9.8K-token primed
  harness prefix: **119.56 tok/s** (prompt_n=25 after primed restore).
- **Context/KV/NP conditions:** `quant_xs_96k_bench` (NP=10, b=16384, built-in
  MTP draft 6, draft KV q8_0/q5_1, draft ub 64, unified K8V5 KV,
  MTP share, ctx-checkpoints 0, request broker on): single-stream non-syn
  mean xxs_131k 50.3 tok/s vs xxs_96k 64.7 vs xs_96k 44.7 vs xs_65k 57.5;
  synthetic 130.7-136.4 tok/s. Real harness-prompt benchmark xxs_131k median
  pure decode 132.9 tok/s (3 branches x 1400, acceptance 87.9%).
- **Harness config probes** (`agents_config_probe`, k=6, MTP-8): queue on
  199.3 agg vs queue off 183.3; backend sampling off 199.3 vs on 182.4;
  ctx 4k/7k/10k = 153.8/185.3/173.8 agg. Production default ctx 131072/np8
  (not 262144) avoids capacity-bookkeeping decode penalty; `--cache-ram 0`
  in fast profile; request broker batches concurrent slots.

### Harness-condition probe result (jobs 2e62296d, 43e57a69)

Same real T20 raw prompt (4,898 tokens, 512 decode), 1 request, 512 tokens:

| config | tok/s | drafts accepted | notes |
|---|---:|---:|---|
| kvc-opt, unified KV 131k/np8, built-in MTP depth 3 | **115.44** | 380/390 = 97.4% | valid JSON |
| kvc-opt, unified KV 131k/np8, built-in MTP depth 8 | **120.75** | 443/539 = 82.2% | valid JSON |
| kvc-opt, unified + tuned flags (GGML_KVC_ATTN=1, CTK q8_0, CTV q5_1, draft KV q8_0/q5_1, draft ub 64) MTP8 | **125.04** | 445/521 = 85.4% | valid JSON |
| kvc-opt, unified, no-spec | 59.05 | - | valid JSON |
| basalt, per-seq KV, built-in MTP depth 3 | **96.44** | 381/390 = 97.7% | works without unified KV |
| basalt, per-seq KV, built-in MTP depth 8 | **104.31** | 443/540 = 82.0% | |
| basalt, per-seq KV, no-spec | 60.54 | - | matches earlier baseline |
| basalt, per-seq KV, DFlash2 Q4_K depth 2 | 59.89 | 245/531 = 46.1% | same as earlier A/B |
| kvc-opt, per-seq KV, DFlash2 Q4_K depth 2 / depth 3 | 56.57 / 52.35 | 245/529, 271/717 | |
| kvc-opt, per-seq KV, built-in MTP depth 3 / depth 8 | 87.04 / 94.71 | - | |
| basalt, unified KV, no-spec / built-in MTP | 61.02 (garbage `{!!!!`) / 33.3 (0% acc) | 0/1527 | basalt lacks working unified-KV QSA path |
| kvc-opt, unified, MTP8, synthetic 7K prompt | **101.93** | 452/470 = 96.2% | reproduces ~108 tok/s bench family |
| kvc-opt, unified, no-spec, synthetic 7K prompt | 55.83 | - | |
| kvc-opt, per-seq, no-spec real | 60.07 | - | |

### Parallel performance probe (job 4cc51459, k=6, real T20 prompt, 512 tokens each)

| config | per-agent mean | aggregate pure decode | aggregate wall | draft accepted |
|---|---:|---:|---:|---:|
| kvc-opt, unified 131k/np8, built-in MTP depth 8 | **50.55** | **278.92** | 237.79 | 2639/3399 = 77.6% |
| kvc-opt, unified, no-spec | 29.02 | 164.12 | 149.16 | - |
| kvc-opt, unified 262k/np10, MTP8, synthetic 7K | 33.09 | 180.71 | 141.09 | 2713/2803 = 96.8% |
| basalt, per-seq 262k/np10, built-in MTP8 | 30.93 | 176.79 | 170.45 | 2644/3360 = 78.7% |
| basalt, per-seq, no-spec | 31.65 | 189.88 | 185.86 | - |
| basalt, per-seq, DFlash2 Q4_K depth 2 | **14.76** | **86.85** | 85.37 | 1482/3163 = 46.8% |

Parallel takeaway: DFlash2 Q4_K is ~46% of the per-seq no-spec aggregate
(86.9 vs 189.9 tok/s) and ~31% of production kvc unified MTP8 (278.9 tok/s).
Built-in MTP depth 8 under production unified KV is the best parallel config
(278.9 tok/s, 1.70x kvc no-spec 164.1); under basalt per-seq it only matches
per-seq no-spec (176.8 vs 189.9). DFlash2 wins nothing in the parallel regime;
its per-round verify batch of 6x3=18 tokens also exceeds the tuned few-row
WMMA range (max 16 columns) for Q4_K, further eroding its single-stream edge.

Answer to "equivalent speed?": **No.** Production built-in MTP under the
harness conditions is ~1.6-2.2x faster than our DFlash2 Q4_K (96-125 tok/s vs
56-60 tok/s) on the same prompt, with 82-97% acceptance vs 46% for DFlash2.
DFlash2 Q4_K only reaches parity/+small gain over the 60 tok/s no-spec
baseline; it is not equivalent to the harness's built-in-MTP throughput.
Basalt bundle also cannot run the unified-KV production config correctly
(garbage/no acceptance); kvc-opt is required for unified KV + MTP.

Implication: the earlier "DFlash2 loses to MTP" conclusion compared external
`-md` drafters under per-seq KV on the basalt bundle, not the production
built-in-MTP + kvc-kernel + unified-KV conditions where the model hit
73.9-134 tok/s. A controlled probe of production conditions
(`tools/run_harness_conditions.py`, job-005c09c4) was queued but blocked
behind another agent's long job.

## DFlash2 verify optimisation RESULTS (2026-12-24 ~06:05)

Per-round SPEC_TIMING (LLAMA_SPEC_TIMING=1, real 4870-token prompt, k=1,
512 tokens, depth 3, same job alternating arms):

| arm | tok/s rep0/rep1 | draft med | decode med | process med | round med | acceptance |
|---|---:|---:|---:|---:|---:|---:|
| nospec | 60.61 / 60.69 | - | - | - | - | - |
| dflash23 Q8 drafter | 49.92 / 50.05 | 12.31 ms | 28.51 ms | 0.33 ms | 41.17 ms | 36.7% |
| dflash23 Q4_K drafter | 61.87 / 62.67 | 3.73 ms | 28.68 ms | 0.31 ms | 32.75 ms | 36.4% |

Reverse-order repeat (q4k, q8, nospec): q4k 58.57/62.06, q8 46.84/50.00,
nospec 58.89/60.57. Consistent: Q4_K drafter makes dflash23 ~3-4% faster
than the no-spec baseline (62.3 vs 60.7 tok/s), while the Q8_0 drafter was
~18% slower.

Why: the drafter Q8_0 weights (400.7 MiB; 49 Q8_0 tensors) use the MMVQ path
at verify/draft batch ncols=4, and on the long prompt draft() cost 12.3 ms vs
3.7 ms for Q4_K. Quantizing the DFlash2 drafter block/fc/hidden weights to
Q4_K (selector predecessor/successor tables kept Q8_0, F32 tensors kept F32)
shrinks it to 272.96 MiB and routes the 4-column matmuls to the tuned RDNA4
few-row WMMA path (mmq-few supports Q4_K for ncols 3..16; Q8_0 is unsupported
there). Output/acceptance: 731 draft tokens, 266 accepted = 36.4% vs 727/267
= 36.7% baseline; greedy outputs for the list-numbers prompt were
token-identical across nospec/Q8/Q4K.

Files: `buildchain/stq_bench/dflash2_q4k.gguf`,
`tools/make_dflash_tensor_types.py`, `tools/run_dflash2_ab.py`,
`tools/run_dflash2_ab2.py`, `tools/verify_dflash_outputs.py`.
Probe (short chat prompt): Q8 115.6 tok/s -> Q4K 144.6 tok/s.

Depth sweep with Q4_K drafter (same real prompt, k=1, 512 tokens, 2 reps):
dflash21 (depth 1) 51.2 / 63.2; dflash22 (depth 2) 62.5 / 63.7;
dflash23 (depth 3) 58.6 / 62.1 and 61.9 / 62.7; dflash24 (depth 4)
34.2 / 52.7; dflash25 (depth 5) 46.6 / 50.9. Depth 4 drops because the
RDNA4 MMVQ MUL_MAT_ID path for IQ2 experts is tuned only up to 4 tokens
(`get_mmvq_mmid_max_batch_rdna4`: IQ2_* = 4); depth 5+ pushes MoE experts
into generic MMQ. Depths 2-3 with the Q4_K drafter are the best arms.

Per-round phase split (Q4_K, real prompt): draft ~3.7 ms, verify decode
~28.6 ms (4 tokens; = ~21 ms short-context + long-context/rollback cost),
feature-injection process ~0.3 ms, checkpoint 0.0 ms. The verify decode
uses the tuned RDNA4 paths already: dense Q4_K/Q5_K matmuls at ncols=4 use
mmq-few WMMA (min ncols 3); MoE IQ2/IQ3 MUL_MAT_ID at 4 tokens uses MMVQ
(max batch 4); Q6_K at ncols 4 uses MMVQ (few-row min is 5). Round overhead
is therefore dominated by the target verify decode, not drafter/checkpoint
bookkeeping. Copy of the optimized drafter:
`models/qwen4-35b-a3b-iq2xxs/DFlash2/Qwen4-35B-A3B-DFlash2-Q4_K.gguf`.

## DFlash2 verify optimisation work (2026-12-24 ~05:30)

Objective: implement DFlash2 verify optimisations (batched verify path, MoE
grouping, round overhead, depth) and prove functional/faster.

Findings from fork code study:
- DFlash2 round = draft() forward (noise block n_draft+1) + target verify
  decode (n_draft+1 tokens) + process() second draft forward (feature
  injection) + draft checkpoint update/load (~10 MiB), plus selector sampling.
- build has FORCE_MMQ=1 ("ROCm: FORCE_MMQ = 1" in system_info): all quantized
  matmuls incl. verify ncols=4 and MoE mul_mat_id go through generic MMQ.
- Fork's few-row MMQ (mmq-few) RDNA WMMA path: only Q4_K/Q5_K/Q6_K/IQ4_NL and
  has_ids (MoE) -> returns 0 (not used). IQ2_* not supported there.
- target verify MoE read amplification: batch of 4 tokens hits ~47 distinct
  experts/layer vs 8 -> ~1.67 GiB expert read vs 0.28 GiB single token.
- Implemented env-gated timing (LLAMA_SPEC_TIMING=1) in
  tools/server/server-context.cpp: prints per-round draft/decode/process/ckpt
  ms; rebuilt build-hip-basalt (BUILD_OK), copied to bundle.
  Measurement job queued: job-580cc95d (probe_mtp_acceptance --spec
  draft-dflash2 --depth 3, tokens 96).

## Single-stream (k=1) real-prompt sweep (job-e09f498f, 2026-12-24 ~03:50)

basalt build, per-seq KV, 1 agent x 512 tokens, real T20 prompt, 2 reps:

| arm | tok/s (rep0 / rep1) | acceptance |
|---|---:|---:|
| **nospec** | **59.8 / 61.2** | - |
| mtp3 | 36.9 / 37.3 | 92% (374/408) |
| mtp5 | 28.9 / 34.0 | 72-87% |
| mtp7 | 33.4 / 34.7 | 87-89% |
| dflash23 | 45.3 / 50.0 | 37% (267/727) |
| dflash27 | 35.5 / 42.0 | 18% (286/1555) |

Even single-stream, drafting loses (MTP depth 3 with 92% acceptance is 37 vs
60 tok/s = -38%): the draft/verify path costs more than the steps saved on
this build/card. This closes the last open question.

## FINAL VERDICT (superseded 2026-12-24 ~06:40 for DFlash2 single-stream)

**Superseding result: quantizing the DFlash2 drafter to Q4_K makes
single-stream DFlash2 depth 2-3 faster than the no-spec baseline.**

Final paired job (same GPU job, real 4870-token T20 prompt, k=1, 512
tokens, 3 reps per arm, `buildchain/basalt_bench/final_*.json`):

| arm | tok/s rep0 / rep1 / rep2 | draft acceptance |
|---|---:|---:|
| nospec | 44.16 / 45.32 / 47.35 | - |
| dflash22 (Q4_K drafter) | 63.64 / 63.63 / 63.79 | 250/520 = 48.1% per token (mean len ~2.0) |
| dflash23 (Q4_K drafter) | 62.01 / 62.26 / 62.30 | 266/731 = 36.4% (mean len 2.09) |

Earlier paired runs in cooler GPU state: nospec 58.9-60.7 tok/s,
dflash23 Q4_K drafter 61.9-62.7 tok/s; dflash23 Q8_0 drafter 46.8-50.0
tok/s. Across runs the Q4_K drafter wins by ~3-6% over no-spec
single-stream, and the Q4_K quantization fixes the main DFlash2 overhead:
`draft()` dropped from 12.3 ms/round (Q8_0, long prompt) to 3.7 ms/round
(Q4_K) by moving the 4-column drafter matmuls from MMVQ/Q8_0 to the RDNA4
few-row WMMA path and halving drafter bytes. Functional check: greedy output
for the list-numbers prompt is token-identical between nospec, Q8 drafter and
Q4_K drafter; debug logs/scores remain in `ab*_q4k*.json` and
`final_*_q4k.json`.

Still true / unchanged: STQ is a quality loss; aggregate (6-stream) drafting
was net-negative and the single-stream gain here is modest (~+4%). Artifacts:
`models/qwen4-35b-a3b-iq2xxs/DFlash2/Qwen4-35B-A3B-DFlash2-Q4_K.gguf`,
`tools/make_dflash_tensor_types.py`, `tools/run_dflash2_*.py`,
`tools/verify_dflash_outputs.py`; fork instrumentation in
`tools/server/server-context.cpp` (LLAMA_SPEC_TIMING).

## Original FINAL VERDICT (2026-12-24 ~03:55)

No improvement found on any tested path:
- STQ (converted, equal footprint): PPL 6.736 vs 6.325 (-6.5%), speed neutral
  / -3%; native STQ serving would need new ggml type + HIP kernels, VRAM fits
  (~9.7 GiB) but speed at best parity and quality unproven.
- DFlash2/MTP drafting: functional (92-96% MTP acceptance on real prompts) but
  net negative for aggregate (6-stream) AND single-stream decode; production
  unified-KV config: MTP 0% acceptance, DFlash2 verify bug (accepts all).
- Kernel fork build: parity with baseline under identical conditions.
- Combined arm: not run (no individual win to combine).
Do NOT notify other agents to adopt anything. docs/plans/STQ_PORT.md is the full record.
Assets kept: fork branch+build, validated STQ decoder/converter, ROCm IQ2
quantizer port, hardened bench harness, negative-result documentation.

## Real-prompt sweeps + unified-KV DFlash2 verdict (2026-12-24 ~03:1x)

Prompt: results/prompt_dumps_t20/prompt_00003.json (19263 chars ~5K tokens,
real harness T20 prompt; per-agent suffix realistic task text).
- Per-seq KV, 6 streams (job-dd97f609, basalt): nospec 186.1/197.4; mtp3
  114.1/113.6 (acc 96%); mtp5 108.5/107.3 (87%); mtp7 101.3/72.8 (82%);
  dflash23 76.6/87.7 (36%); dflash27 58.6/65.7 (17-18%). All drafting arms
  net negative for 6-stream aggregate even with 96% MTP acceptance.
- probe-unified-dflash2 (job-c50f8f57): nospec 45.5 tok/s produced text
  "1 2 3 3 4 4 ..."; dflash27 177.9 tok/s returned EMPTY content with
  draft_n 83 / accepted 83 (100%). TEXTS IDENTICAL: False -> the unified-KV
  DFlash2 "+40%" is a broken verify path (accepts all drafts, wrong output),
  NOT a win. Prod-config drafting is dead (MTP 0% acc, DFlash2 broken verify).
- Single-stream (k=1) real-prompt sweep queued job-e09f498f to test drafting's
  classic win case (nospec, mtp3/5/7, dflash23/27, basalt, per-seq KV).

## STQ EVAL RESULT (job-81a30396, 2026-12-24 02:58): NOT an improvement

llama-perplexity (128 wikitext chunks, n_ctx 2048, q8_0 KV, same binary):
- baseline UD-IQ2_XXS: PPL **6.3246 +/- 0.0424**
- STQ-converted model: PPL **6.7360 +/- 0.0461** (+6.5% relative, ~6 sigma worse)

llama-bench (-ngl 99, q8_0 KV):
- pp2048: baseline 993.18 +/- 6.36 vs STQ 655.59 +/- 4.18 (-34%; suspect host
  contention or offload difference - both report identical 21.78 GiB / 56.38 B /
  ngl 99; types verified identical (0 mismatches, same histogram); re-check
  under quiet conditions)
- tg128: baseline 60.24 +/- 1.10 vs STQ 58.45 +/- 1.02 (~-3%, near noise)

So converting STQ -> IQ2 at equal footprint/type allocation loses ~6.5%
perplexity: the STQ trellis rounding does not survive requantization better
than the baseline's calibrated IQ2 rounding (double-quantization kills the
trellis advantage). True STQ quality would need trellis decoding at serving
time (new ggml type + kernels) - a major project.

## Prod-config matrix (job-cd9b54de, 2026-12-24, e2e base_env mirror)

unified KV + ctk q8_0 + ctv q5_1 + MTP depth 8 + request queue + KVC_ATTN=1,
ctx 131072, np 10, 6 agents x 512 tokens, 2 reps:

| arm | basalt agg tok/s | baseline agg tok/s |
|---|---:|---:|
| nospec | 212.6 / 212.0 | 212.1 / 213.4 |
| mtp8 | 55.8 / 56.0 (0/24312 acc) | 52.7 / 56.7 (0 acc) |
| dflash27 | **297.2 / 296.2** (2682/2682 acc) | 297.9 / 305.5 (2682/2682) |

1. Both builds measure the same ~212 nospec under prod config (earlier
   cross-build gap was contention noise).
2. MTP-8 + unified KV = ZERO draft acceptance on both builds (the e2e
   base_env uses this combo -> MTP is pure overhead there).
3. DFlash2-7 + unified KV reports 100% acceptance (every drafted token
   accepted, identical counts across reps/builds) and 297-305 tok/s (+40%).
   Implausible (per-seq acceptance was ~40%) -> likely the unified-KV verify
   path auto-accepts -> outputs would be wrong. Correctness probe queued:
   job-c50f8f57 (greedy nospec vs dflash27 texts must match; one prompt, 96 tok).

## Clean depth sweep (job-5c5e3206, 2026-12-24, per-seq KV, uncontended)

Basalt build, 6 agents x 512 tokens, 2 reps; nospec ~170 aggregate tok/s
(earlier noisy runs at 55-85 were contention artifacts):

| arm | aggregate tok/s (rep0 / rep1) | acceptance |
|---|---:|---:|
| **nospec** | **172.7 / 167.4** | - |
| mtp3 | 76.3 / 82.8 | ~88% |
| mtp5 | 59.4* / 97.8 | ~88% |
| mtp7 | 70.7 / 81.2 | ~79% |
| dflash23 | 92.4 / 91.5 | ~61% |
| dflash25 | 78.7 / 62.9 | ~47% |
| dflash27 | 83.4 / 100.4 | ~40% |

*short rep (one agent returned early). Conclusion: at 6-way aggregate decode,
all drafting arms are net negative when the GPU is already saturated by the
6 slots (draft + verify overhead > saved steps). Single-stream drafting is
the known-good case; the production-config matrix (unified KV/K8V5/MTP-8)
job-cd9b54de is running to test the e2e base_env combination.

## STQ serving model DONE (2026-12-24 01:48)

qwen4-35b-stq-iq2.gguf written: quant size 22302.41 MiB (3.3185 BPW) =
21.79 GiB, identical footprint to the baseline (11.06 + 10.73 GiB).
Types copied per-tensor from baseline (Unsloth Dynamic). stq-eval gpuq job
submitted (job-81a30396: llama-perplexity 128 chunks + llama-bench on
baseline vs STQ). Depth sweep job-5c5e3206 running (non-yield structure OK,
GPU 100%); prod-config job-cd9b54de queued.

## Weight comparison + baseline type tally + requeues (2026-12-24 ~02:15)

- STQ-decoded vs baseline IQ2_XXS expert weights DO differ (same BF16 base,
  different quantization). Sampled gate experts (0:0, 0:137, 5:7, 20:100):
  cosine 0.875-0.896 (mean 0.886), relative RMS difference 0.47-0.52 (mean
  0.50), RMS magnitude STQ ~0.0265 vs base ~0.0281.
- Baseline UD-IQ2_XXS is Unsloth **Dynamic**: expert tensor types vary per
  layer. gate/up: 24 IQ2_XXS + 8 IQ2_XS + 8 IQ2_S; down: 24 IQ2_XS +
  8 IQ3_XXS + 8 IQ2_S; nextn (blk.40) Q4_K in both. Earlier uniform mapping
  (all IQ2_XXS/IQ2_XS) would have been unfair vs baseline -> make_tensor_type_file.py
  now copies the baseline's exact per-tensor types for experts
  (iq2_xxs 48, iq2_xs 40, iq2_xxs.. iq2_s 24, iq3_xxs 8), equal footprint.
- Quantize relaunched with the baseline-matched map: PID 11096, 3 threads,
  cores 0-2 (affinity 7), BELOW_NORMAL, DETACHED + CREATE_BREAKAWAY_FROM_JOB
  (survives shell restarts). Helper scripts: make_tensor_type_file.py,
  launch_quantize_detached.py, pin_quantize_3cores.ps1.
- GPU jobs failed in the restart -> requeued without --deferred-gpu:
  job-36d018fe = basalt-draft-depth-sweep, job-0e6f3993 = basalt-prod-config-matrix.

## GPU IQ2 quantizer: XXS validated (2026-12-24 ~01:45)

- tools/gpu_iq2_quantize.py: torch port of quantize_row_iq2_xxs_impl +
  make_qp_quants + kmap/neighbour grid lookup, batched over rows x blocks,
  chunked, --device cuda|cpu.
- tools/validate_iq2_gpu.py (CPU torch): dequant roundtrip with ggml-common.h
  ksigns_iq2xs/iq2xxs_grid -> NMSE 0.1238, weighted NMSE 0.1084, max|err|
  1.554 on x~N(0,0.7); fixed-point re-quantize identical bytes 97.77%.
  VALIDATION OK.
- Still to do: IQ2_XS variant, GPU timing under gpuq (device cuda), full-model
  integration (feed tensors from the fp16/q8_0 GGUF, write the quantized GGUF),
  byte-compare vs the llama-quantize ground truth once the CPU run finishes.
- CPU llama-quantize PID 4028 pinned to cores 0,1,2 via ProcessorAffinity=7
  (user request: cap at 3 cores / 37.5% CPU).

## GPU IQ2 quantizer port started (2026-12-24 ~01:20)

llama-quantize is CPU-only (ggml_quantize_chunk host path; no backend/device
code). User asked to move quantization onto the GPU because the CPU run was
throttling the machine. Interim: CPU quantize relaunched at 6 threads,
BELOW_NORMAL priority, detached (launch_quantize_detached.py, PID 4028).
GPU port progress: tools/gpu_iq2_tables.py extracts kgrid_2bit_256/512 from
ggml-quants.c and ports iq2xs_init_impl (grid, kmap over 43692 base-3
patterns, neighbour lists, nwant=2) to numpy; validated grid_map_ok/nb_ok,
saved buildchain/stq_bench/iq2_tables.npz. Next: make_qp_quants in torch,
IQ2_XXS block quantizer (signs, -6..6 scale sweep, grid/neighbour lookup,
refinement, block_iq2_xxs packing), IQ2_XS variant, byte-compare against the
CPU llama-quantize output on an expert tensor, then run under gpuq.

## Quantize unblocked (2026-12-24 00:30)

The real STQ requantize is running: llama-quantize --allow-requantize
--imatrix (unsloth imatrix, 0.36 GiB) --tensor-type-file stq_tensor_types.txt
(912 entries) fp16 -> IQ2_XXS. Key finding: llama-quant.cpp:805 gates manual
--tensor-type overrides on ggml_is_quantized(default_type); the positional
default MUST be a quant type (IQ2_XXS). With default F32 every override is
ignored and everything bloats to F32. Log shows experts -> iq2_xs/iq2_xxs,
non-experts back to their original types (q8_0/q4_K/q6_K/bf16/f16).
Also: gpuq scheduler had two wedged listeners (pid 4072/4240) after the
restart; killed both and restarted once (pid 9340) - all 4 jobs adopted
(depth sweep, radix cacheram, radix blocktable, prod-config matrix).
