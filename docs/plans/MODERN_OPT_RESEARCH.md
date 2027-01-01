# Modern LLM inference/model optimization research — candidates to test

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


Date: 2026-12-22
Target: RX 9060 XT 16 GB (RDNA4/gfx1200, 265 GB/s measured copy, 40 TFLOPS FP16),
Qwen4-35B-A3B (hybrid recurrent + QSA sparse attention + MoE + MTP), llama.cpp
ROCm fork with radix/block-table cache, and the standalone KVC compact-KV kernel.

Scope: this note collects 2025–2026 work relevant to the current bottlenecks
(decode attention memory/scatter floor, KV memory, radix/prefix reuse, MoE
weight streaming, speculative decode) and turns each into a concrete hypothesis
and test for our local setup. It does not replace `docs/plans/DECODE_LEVERS.md`,
`docs/plans/KVC_PROTO_REPORT.md`, `docs/plans/RADIX_CONTEXT_PLAN.md` or `docs/plans/RESULTS.md`.

## 1. What the current measurements say

- Full-model decode at short/medium context is dominated by ~17 ms/token of
  non-attention work (weights/MoE/expert dispatch); attention at QSA `top_k=2048`
  is only ~0.5 ms/token with the new KVC kernel. At ~99K, replacing the q8/QSA
  attention path is the ~3x decode lever; at short context MoE/MTP dominates.
- KVC compact decode is memory-scatter limited for dense random ids:
  - unique KV bytes: `928*n`; streaming floor @265 GB/s = 1.99/7.39/28.99 us.
  - empirical zero-math scatter floor = 14.30/30.13/59.81 us (n=512/2048/8192).
  - cache-line over-fetch: 1.103x at 64 B lines, 1.379x at 128 B lines.
  - KVC attention canonical ~34.65/51.06/107.16 us; regression
    `14.63 + 5.61 ns/id` floor vs `30.77 + 9.35 ns/id` attention.
- Radix works: ~4-9x branch/fork wall wins, ~3-4x parked/archive access,
  compact 64-cell page = 59,392 B/layer (2.2x smaller than FP16 KV). Remaining
  server gaps: KVC1 per-channel scaling, q5_1 parity bug, optional fused
  append/decode, QSA indexer/page alignment.
- Harness/aggregate wins already captured: `-ub 256` (~1.9-2x T20/T240),
  30K prefill 3.6x, MTP +36-39%, prompt compaction, 6-7 agents concurrency,
  context-auto skeleton, request broker on, backend sampling off.

## 2. Papers / systems surveyed (2025–2026)

### Attention sparsity / KV cache

1. **Kascade** — *A Practical Sparse Attention Method for Long-Context LLM
   Inference* (Microsoft Research India, arXiv:2512.16391v2, 2026).
   - Key idea: post-softmax attention is sparse, and top-k key identities are
     highly stable across nearby layers; compute exact top-k only at
     DP-selected *anchor* layers and reuse indices in intermediate *reuse*
     layers.
   - Important details: anchor selection via dynamic programming over a
     cross-layer similarity matrix; head-aware head-remapping; post-softmax
     query pooling aligned to GQA/tiles; tile-level top-k; layer 0 dense.
   - Reported: up to **4.1x decode / 2.2x prefill attention speedup** vs
     FlashAttention-3, with LongBench/AIME-24 accuracy near dense (~10% top-k).
   - Link: <https://arxiv.org/abs/2512.16391>

2. **FlexiCache** — *Leveraging Temporal Stability of Attention Heads for
   Efficient KV Cache Management* (MLSys 2026, arXiv:2511.00868v2).
   - Key idea: KV heads differ in temporal stability of their top-K KV pages;
     classify stable vs unstable heads. Keep full KV for unstable heads on GPU;
     for stable heads keep only top-K pages on GPU, offload the rest to host,
     rerank periodically (e.g., every 16 steps), transfer only promoted pages.
   - Min-max page scoring on GPU, hierarchical block allocator, dirty-tracked
     block table, physical block recycling, null block, background transfer
     overlap.
   - Reported: up to **4x decode kernel**, **70% less GPU memory**, **1.38–1.55x
     throughput / 1.6–2.1x lower latency**, ~99% accuracy retention.
   - Link: <https://arxiv.org/abs/2511.00868>

3. **LongCA-bench** — *From Kernel Efficiency to Distributed Context
   Parallelism* (arXiv:2510.17896, 2025).
   - Findings relevant here: sparse attention kernels vary widely; FlashInfer
     performs better with block size **128** than 64; metadata/OOM costs scale
     with block count; FA2 sparse vs VSA/Triton tradeoffs.
   - Link: <https://arxiv.org/abs/2510.17896>

4. **FlashMLA** (DeepSeek; DeepSeek-V3.2/V4/V4.1 sparse attention kernels).
   - Token-level sparse prefill/decode kernels with **FP8/FP4 KV cache**;
     fused **Q-norm + Q-RoPE + attention + conjugate O-RoPE + cast** kernel;
     sparse metadata/tile scheduler; reports large sparse speedups (e.g.,
     up to 410–640 TFLOPs on Hopper/other hardware).
   - Lesson: fuse small per-head ops around attention (norm/RoPE/scale/rotate/
     quantize/unrotate) and optimize sparse metadata; raw FP4/FP8 KV is the
     next memory-density step after Q8/Q5.
   - Link: <https://github.com/deepseek-ai/FlashMLA>

5. **TurboQuant** — *Online Vector Quantization with Near-optimal Distortion
   Rate* (Google Research, ICLR 2026, arXiv:2504.19874).
   - Training-free, calibration-free online vector quantization; random
     rotation + Lloyd-Max MSE-optimal scalar quantizer, plus QJL for unbiased
     inner products; supports quantized attention directly on compressed codes.
   - Reported 2.5–4 bits/value, 3.8–5.7x KV memory compression with near-dense
     quality on Mistral-7B; implementations show per-channel outlier-aware
     quantization.
   - Link: <https://arxiv.org/abs/2504.19874>,
     <https://github.com/OmarHory/turboquant>

6. **Kitty** — *Accurate and Efficient 2-bit KV Cache Quantization with Dynamic
   Channel-wise Precision Boost* (arXiv:2511.18643, 2025).
   - Page-centric 2-bit KV layout + dynamic channel-wise precision boost for
     outliers; reports up to **8x larger batch sizes** with accuracy retention.
   - Link: <https://arxiv.org/abs/2511.18643>

7. **SageAttention / SpargeAttention** (2025–2026 low-bit attention line).
   - Low-bit (INT8/FP8) attention with per-block scaling and sparse
     outlier-aware handling; relevant as an accuracy-vs-throughput candidate for
     QK/PV once KV is compressed, subject to RDNA4 instruction support/quality.

### Speculative decoding / serving with cache misses

8. **Callo** — *Serving Cache-Miss Requests with Speculative Decoding on
   Invalidated KV under Prefill-Decode Disaggregation* (arXiv:2611.18459v1,
   2026).
   - Key idea: editing earlier context invalidates the suffix KV; instead of
     waiting for exact re-prefill, draft on the **invalidated (repositioned) KV
     cache** with the target model while the exact suffix KV is recomputed in
     parallel; stream updates in place, verify against exact KV, commit only
     exact tokens.
   - Motivation data: on SWE-bench Verified edit-policy sessions, **79% of
     requests have edit-induced misses**, median **3.1k tokens re-prefill**,
     with ~2.5k reusable invalidated KV tokens (p50).
   - Link: <https://arxiv.org/abs/2611.18459>

9. **Speculative speculative decoding / speculation cache (Saguaro, 2026)**.
   - Key idea: cache draft continuations keyed by prefix/verification outcomes;
     predictor chooses likely acceptance outcome; adaptive fallback (high-quality
     vs cheap/random/n-gram) by batch size; reported up to ~3x speculative
     decoding (161.8 tok/s) in 2026 blog summaries.
   - Link: <https://www.getmaxim.ai/blog/speculative-speculative-decoding-how-researchers-are-teaching-llms-to-think-ahead-of-themselves/>

### MoE / expert GEMM (largest full-model decode lever here)

10. **SonicMoE** (Dao-AILab, 2026) and **TritonMoE** (2026).
    - Treat MoE as varlen-M grouped GEMM; persistent/cache-aware tile
      scheduling; fused **gate+up GEMM with in-register SwiGLU** to avoid
      materializing intermediate projections (reports ~35% less memory
      traffic); asynchronous scatter+sum expert aggregation epilogue.
    - Links: <https://tridao.me/blog/2026/sonicmoe-blackwell/>,
      <https://arxiv.org/pdf/2605.23911>

11. **PyTorch persistent cache-aware grouped GEMM** (2025).
    - Persistent kernel + grouped launch ordering by expert/L2 reuse gives
      **1.33x speedup** and **+60% L2 cache hit rate** on tested MoE shapes.
    - Link: <https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/>

12. **GC-MoE** — *Overlapping Expert-Parallel Token Dispatch with FP8/FP4
    Grouped GEMM via Disjoint Execution Partitions* (arXiv:2611.04222, 2026).
    - Overlaps dispatch/finalization with grouped expert matmul; fuses SwiGLU
      and route weighting; reports 1.14–1.28x speedups over Mega MoE at decode
      on GLM-5.2/DeepSeek-V4.1-Flash.
    - Link: <https://arxiv.org/abs/2611.04222>

13. **BR-MoE** — memory-budget-aware per-expert bit/rank allocation + fused
    grouped GEMM (ACM DOI 10.1145/3832810.3832877, 2025/2026).
    - Offline sensitivity profile + ILP knapsack per expert; fused grouped
      expert GEMM; relevant to fitting/serving Qwen4 on 16 GB.

14. **MiLo** — *Efficient Quantized MoE Inference with Mixture of Low-Rank
    Compensators* (arXiv:2504.02658, 2025).
    - INT3 × FP16 mixed-precision GEMM; ~1.2x over Marlin at larger batch via
      low-rank compensation for quantization error.
    - Link: <https://arxiv.org/abs/2504.02658>

## 3. New hypothetical papers/experiments to run locally

These are the concrete "testable hypotheses" I recommend turning into small
probes before server integration.

### H1. **Kascade-QSA: cross-layer QSA top-k reuse (and temporal anchor schedule)**
- Question: on Qwen4's ~10 full-attention layers, how stable are QSA selected
  cells/heads across adjacent layers and across steps? If overlap is high,
  compute indexer/top-k on anchor layers and reuse selected IDs (with
  head-remapping/GQA pooling) on reuse layers.
- Test: instrument QSA selection logs on 2–3 real prompts; compute per-head
  Jaccard/attention-mass recall between layer i and i+1/i+2; then prototype ID
  reuse in the standalone KVC/QSA path and measure attention+indexer time and
  NIAH/code-task accuracy.
- Expected: removes per-layer selection and/or shrinks effective sparse work;
  Kascade reports up to 4.1x decode attention; with QSA already sparse the
  gain is more likely in selection/indexer overhead and selected-ID locality
  (sorted/grouped IDs) than in dense-FA speedups. Risk: Qwen4 QSA per-layer
  selection may be less cross-layer stable than dense attention; must verify
  recall.

### H2. **FlexiRadix-KVC: head-stability-aware hierarchical compact KV on radix pages**
- Question: combine FlexiCache's head temporal stability with our 64-cell
  radix/COW pages and K8V5 compact layout. Keep full KV for unstable heads on
  GPU; for stable heads keep only top-K pages GPU-resident and park the rest in
  the existing host archive / page store; rerank periodically every 8–16 steps.
- Test: first offline classify Qwen4 KV/top-k page stability (requires logging
  selected ids/pages per head across decode steps on a few prompts); then add a
  probe measuring GPU memory saved, promoted-page copy bytes/time, and decode
  quality/time. Reuse `LLAMA_KV_BLOCK_TABLE` page table and host archive.
- Expected: larger batch/concurrency/longer contexts in 16 GB (FlexiCache
  reports up to 70% memory reduction, 1.4–2.1x latency/throughput); with our
  compact pages the host traffic is 2.2x smaller. Risk: QSA top-k selection may
  already be global rather than per-head; host-transfer latency and block-table
  metadata overhead (our block-table currently near parity).

### H3. **CalloRadix: speculative drafting on invalidated radix KV during edits**
- Question: our coding-agent harness edits repo files between turns, causing
  prefix invalidation. How often do edit-induced misses occur and how many KV
  tokens remain reusable? Can we draft on the stale/repositioned radix KV while
  exact suffix prefill runs in parallel, then verify against exact KV?
- Test (CPU first): analyze existing `ls*_e2e_bench` / agent logs for prompt
  edit patterns (common prefix, invalidated suffix length, reusable tokens).
  Then prototype in the server: fork/retain invalidated cells, run draft decode
  on them with target/draft model in spare capacity, verify exact when suffix
  KV arrives.
- Expected: Callo reports 79% edit-induced misses and median 3.1k re-prefill
  tokens on SWE-bench-style sessions; could cut edit-turn TTFT/wall time
  substantially when the agent has spare compute. Risk: complex in-place KV
  streaming/position correction and exact verification; needs safe fallback;
  our small 16 GB GPU has limited spare capacity.

### H4. **SpecuCache-MTP: outcome-keyed draft/speculation cache for agent templates**
- Question: repetitive code/template prompts in this harness reach 100% MTP
  acceptance (119.5 tok/s vs 73.9 real-code). Can we cache likely draft
  continuations keyed by prefix/verification outcome and prefill draft tokens
  opportunistically? Use adaptive cheap fallback (n-gram/random) at larger
  batch.
- Test: add a small speculation cache around the existing MTP draft path on
  repetitive vs real-code tasks; measure accepted tokens/round, decode tok/s,
  extra memory, exactness with verification. Compare to plain MTP depth 8.
- Expected: 161.8 tok/s (~3x) reported by 2026 Saguaro summary in best cases;
  local repetitive-code ceiling already ~119.5 tok/s. Risk: fabrication if
  deterministic verification is not exact; cache hit rate depends on task
  repetitiveness.

### H5. **TurboQuant/Kitty-style 2.5–4-bit KV on top of KVC rotation**
- Question: K8V5 is 7.25 bits/value (464 B per 256-d K + 256-d V per KV head).
  TurboQuant/Kitty claim 2.5–4 bit KV with near-dense accuracy using random
  rotation + Lloyd-Max / dynamic channel-wise boost. Our KVC already has an
  orthonormal FWHT rotation and KVC1 per-channel scaling, a natural fit.
- Test: simulate 2.5/3/3.5/4-bit rotated KV on Qwen4 recall/KL/NIAH prompts
  (CPU/PyTorch or prototype quantizer), compare KVC1/FWHT K8V5; then implement
  a dequant/dot kernel and measure cold-scatter floor + attention. A 2x byte
  reduction would halve the ~60 us n=8192 scatter floor; a 1.5–2x decode gain
  becomes physically possible if quality holds.
- Expected: 2–3x KV memory/bandwidth reduction; risk is quality especially on
  long-context recall and code, and decode dequant instruction cost.

### H6. **Fused KVC/FlashMLA-style pre/post-attention pipeline + interleaved K/V pages**
- Question: can we remove remaining fixed overhead and line over-fetch by:
  1) interleaving K and V per cell (928 B contiguous; line over-fetch at 128 B
     drops 1.379x → 1.25x, at 64 B 1.103x → 1.067x);
  2) fusing Q scale + FWHT + decode and output inverse-FWHT + scale (FlashMLA
     fuses Q-norm/RoPE/attention/O-RoPE/cast);
  3) fusing split merge via atomics/cooperative kernel to remove ~16 us
     intercept overhead;
  4) testing 128-cell pages vs 64 (LongCA-bench found 128 better for sparse
     kernels; radix hashes currently 64).
- Test: microbenchmark interleaved layout + fused merge in standalone KVC;
  compare n=512/2048/8192 and server graph launch count.

### H7. **MoE-Fusion-Qwen4: fused gate+up grouped expert GEMM + cache-aware schedule**
- Question: implement one kernel per MoE layer that predicates/routes tokens,
  fuses gate/up projections and in-register SwiGLU, streams IQ2_XXS experts
  with persistent/cache-aware tile order, and scatters weighted outputs; compare
  against `llama.cpp` `mul_mat_id` path.
- Test: start with a standalone HIP/ROCm microbenchmark on Qwen4 expert shapes
  (top-k=8, active experts, IQ2_XXS dequant) measuring achieved GB/s vs 265 GB/s
  and event time vs baseline; then integrate behind an env flag and run
  T20/T240 quality+wall gates.
- Expected: `docs/plans/DECODE_LEVERS.md` identifies this as the largest untested decode
  lever; similar grouped-GEMM/cache-order work reports 1.2–1.4x+ on MoE
  kernels, and GC-MoE/TritonMoE report traffic reductions (~35%) and speedups.
  This is where short-context full-model tokens/s can move most.

### H8. **MTP-verify / multi-query KVC attention kernel**
- Question: extend `kvc_decode_attention_gqa_f16_kernel` from one query vector
  per head to `n_q` query tokens (MTP draft verify, multi-agent batch) sharing
  one decoded K/V tile, with mask/tree offsets and online softmax per query.
- Test: add `mode 4` / batched-Q prototype; verify against CPU reference;
  measure speedup on MTP depth-8 verification and multi-agent decode; compare
  occupancy/registers and merge cost.
- Expected: better K/V reuse and arithmetic intensity for the exact workloads
  where multiple query rows hit the same KV (MTP verify, batched agents).

### H9. **Adaptive QSA top-k / local window + page-size(128) tuning**
- Question: tune `top_k` (currently 2048), local window (`QSA_LOCAL=1024`),
  and selection block size on Qwen4 using recall/NIAH and code tasks; use
  cross-layer/temporal reuse to skip indexer work where stable.
- Test: sweep top_k 512/1024/2048 and block/page 64/128 on existing QSA probes
  with quality gates; measure tokens/s and recall.
- Expected: linear attention reduction; quality risk; cheap to test with
  existing probes.

## 4. Prioritized experiment queue (local)

| Priority | Experiment | Cost | Primary metric | Main risk |
|---:|---|---|---|---|
| 1 | Finish KVC u1/sorted/floor3; report fastest proof | low | us/layer, floor ratio | GPU queue |
| 2 | Kascade-QSA cross-layer/step selection overlap logging | low–med | overlap %, recall, attention/indexer time | QSA stability unknown |
| 3 | CalloRadix edit-miss analysis on existing agent logs | low | % edit misses, reusable tokens, wait saved | log parsing/positions |
| 4 | Fix q5_0/q5_1 radix parity; test compact KV + radix server | low | exact output parity, prompt_n, tok/s | q5_1 attention bug |
| 5 | SpecuCache-MTP n-gram/speculation cache probe | med | accepted tokens/round, tok/s, exactness | cache hit rate |
| 6 | KVC layout: interleaved K/V + fused merge + page128 | med | scatter floor, fixed overhead | build/verify |
| 7 | TurboQuant/Kitty 3–4-bit rotated KV quality sim + kernel | med–high | KL/recall, bytes, kernel us | quality degradation |
| 8 | MoE fused grouped GEMM microbenchmark (Qwen4 shapes) | high | GB/s vs 265, layer ms | HIP/Triton implementation effort |
| 9 | Multi-query KVC attention for MTP verify / batches | high | verify step time, tok/s | register/LDS pressure |
| 10 | FlexiRadix head-stability hierarchical host/GPU KV | high | memory saved, latency, accuracy | QSA/head stability, transfers |

## 5. Implementation status (2026-12-22)

- **Kernel diagnostics complete**: `u1` VGPR cap (31.10/48.23/110.74 us),
  sorted ids (34.12/45.34/102.32 us), empty-launch (~11 us/kernel) and 4x-MLP
  floor3 did not beat the canonical median by 2x; see `docs/plans/KVC_PROTO_REPORT.md`
  section 6 and `kvc_merge/diagnostics_summary.py`. The 2x targets
  17.32/25.53/53.58 us are at/below the measured launch+memory floors.
- **H6 partial implementation / result**: interleaved
  `[cell][kv_head][K272][V192]` layout (`kvc_interleave`) verified 0 K/V byte
  mismatches and FP16 attention error <=4.14e-5, but measured slower than
  canonical (39.9/54.1/110.7 us vs 34.6/51.1/107.2 us); append also slightly
  slower (109.9/126.5 us vs 106.8/118.1 us), so the interleaved layout is
  rejected. `kvc_multistream` (1/2/4/6/8 streams) measured aggregate scaling of
  1.67x/1.85x/1.78x at 8 streams (rot0; rotated 2.32x/2.12x/1.55x), ~48k/32k/
  16k token-layers/s aggregate capacity at n=512/2048/8192 - sublinear, as
  predicted. Fused merge and 128-cell pages are not yet implemented.
- **q8_0/q5_1 radix parity result**: after the safe `dequantize_V_q5_1` load
  fix, both fixed generic (`job-e05a2612`) and gated custom kernel
  (`job-8015d98a`) radix probes report c0 == c0_fork in bt0 and bt1 COW arms
  with normal COW logs. Both still echo the suffix on that radix prompt, while
  normal server-check prompts are coherent and the long record answer is exact.
  However the q8_0/q8_0 baseline is also semantically wrong on this probe (alpha
  prompt c0 outputs c1's exact beta tail), so equality only proved determinism;
  the radix/context probe has a baseline contamination/state issue independent
  of q5_1 and the KVC kernel. Fresh-server prompt comparison (`job-19534d87`) is
  queued to isolate it. v2 server check (`job-49e137ba`) confirms dense short
  (`n_ids=256 mask=1`) and compacted long (`n_ids=2051 mask=0`) dispatch.
- **Server layout validated**: `kvc_serverlayout` verifies 0 byte mismatches
  but attention is 30.44/58.35/118.73 us (wins n=512 only; slower at 2048/8192
  vs canonical 51.06/107.16), so it is an integration reference not a canonical
  replacement.
- **H8 implemented and measured**: `kvc_mq/` NQ=2/4 multi-query kernel shares
  decoded K/V tiles across queries. Verification passes 0 K/V byte mismatches
  with **0.0 max_abs_err** vs NQ separate single-query launches; measured MQ
  speedups vs sequential single-query launches are **1.42-1.54x at NQ=2 and
  1.79-2.23x at NQ=4** (n=512 1.92/2.23x, n=2048 2.06/1.88x, n=8192
  1.84/1.79x, rot0/rot1). Clang resource usage: canonical NQ=1 97 VGPR,
  NQ=2 110 VGPR, NQ=4 138 VGPR, all 0 spills. This validates a real ~2x
  multi-query/MTP-verify attention win while preserving K8V5 bytes; it does
  not change single-token decode.
- **H5 measured floor probe (synthetic quality proxy only)**: `kvc_merge/kv_quant_sim.py`
  compares rotated scalar quantizers on synthetic Gaussian/outlier channels.
  K8V5 normalized relative MSE is 0.0007/0.0005; 4/3/2-bit Lloyd-Max are
  0.012/0.035/0.117 (Gaussian), 0.019/0.045/0.130 (outlier channels). With a
  2B per-32 scale per K/V row, 4/3/2-bit packed sizes are 288/224/160 B per
  head vs 464 B K8V5 (1.61x/2.07x/2.90x smaller); a naive proportional random
  floor projection at n=8192 is 37/29/21 us vs 59.8 us. The standalone
  `kvc_h5floor/` probe (gpuq `job-88c793ec`) measured the actual random scatter
  floor for a hypothetical 3-bit 480 B/cell layout: **11.73/16.57/30.25 us**
  at n=512/2048/8192 (vs ~13-14/23-30/56-60 us K8V5 floor), confirming ~2x
  floor reduction. Only 3-bit or lower clears the 2x byte floor, and 3-bit
  already has ~50x baseline synthetic MSE; this is **not** Qwen4 KL/NIAH
  evidence and needs model quality tests before changing K8V5.
- **H9 partial (existing log analysis)**: existing 99K QSA recall logs (f16 KV,
  sparse tile, `qsa-recall-lw99k*.log`) show decode eval ~48.45/48.02/45.99/
  46.21 tok/s at top_k 512/1024/1536/2048, i.e. shrinking top_k below 2048
  changes decode by only ~5% at 99K (non-attention dominates) while risking
  recall. Adaptive top_k is therefore not a 2x lever; quality gates would be
  needed for any top_k reduction.
- **H3 partial (log proxy only)**: `kvc_merge/callo_proxy.py` over the completed
  ls1 e2e log finds 24 model calls with 255,480 prompt tokens (704.4 s prefill);
  18/24 calls have prompt_n >= 3000, totaling 251,714 re-prefilled tokens
  (692.1 s), with largest re-prefills 30,334/25,666/17,239 tokens after edits
  or gate failures. This confirms heavy edit-induced re-prefill exposure in the
  agent loop (Callo target), but the log does not store prompts, so exact common
  prefix/edit-suffix lengths still need prompt instrumentation.
- **H4 partial (text-level proxy only)**: `kvc_merge/specucache_proxy.py` builds
  a causal last-n-token -> next-8 continuation cache from earlier ls1 outputs
  (47,636 tokens over 24 outputs). Exact cache drafts would cover 30.7% (key=1),
  **49.0% (key=2), 50.5% (key=3), 48.1% (key=4)** of later output tokens, with
  `hit_rounds` 5.0k/6.7k/5.4k/5.0k. This supports a structured-output
  SpecuCache-MTP probe (hit rate comes from repeated JSON/template spans), but
  it is not a server MTP measurement and needs exact verification integration.
- **Server integration prep**: `kvc_serverlayout/` implements llama.cpp's
  actual separate-K/V tensor layout (`K=544 B/cell`, `V=384 B/cell`, both heads
  adjacent per cell), built `BUILD_OK` and queued as gpuq `job-4d61bfce`.
  A gated experimental integration (`GGML_KVC_ATTN=1`) in isolated source copy
  `llama.cpp-kvc` (`ggml-cuda/kvc_attn_server.cuh` + `fattn.cu` hook) compiled
  `BUILD_OK` as `build-hip-kvc-opt`; it intercepts generic flash attention and
  compacts QSA top-k masks into selected row ids before calling the KVC kernel.
  Off-vs-on check `job-08039a94` completed: gate matched
  Q[256,1,16,1]/K[256,256,2,1]/V[256,256,2,1] with issued
  `KVC_ATTN: dispatched kvc_server_attn_kernel n_ids=256 mask=1`; both arms
  produced coherent answers and the 10.1K-token record-extraction answer was
  byte-identical. The short 32-token continuation differs after the correct
  first sentence due to arithmetic ordering. A v2 check with distinct-signature
  logging and fixed-build radix probes are queued. See
  `docs/plans/KVC_SERVER_INTEGRATION.md`.
- **H1, H2, H7 (bounded/excluded)**: H1 cross-layer top-k reuse can at most
  remove the ~4.6 ms/token QSA overhead from 21.8 ms/token at 99K (~1.27x total,
  not 2x); H2 is a radix/memory-sharing lever, not per-token decode latency; H7
  MoE fusion is measured at ~1.4 ms of 58.7 ms/token (2.4%, <=1.02x total) and
  is closed by measurement. H6 fused merge can at most save one ~11 us launch
  (~1.47x/1.28x/1.12x at n=512/2048/8192), still above the 2x targets; 128-cell
  pages are radix I/O, and H9 top-k tuning gives ~5% at 99K. See
  `docs/plans/KVC_PROTO_REPORT.md` section 8.1 for the full H1-H9 bound table.

## 6. Bottom line

- The current KVC kernel work is near the practical scatter-access floor for
  random 464 B rows; the remaining wins there are layout/fusion (H6) and
  compression (H5), plus binding/sorting/MLP tests already queued.
- The biggest full-model gains are **MoE grouped/fused expert GEMM** (H7),
  **MTP/speculation caching and multi-query verification** (H4/H8), and
  **radix + sparse/hierarchical KV** (H2/H3/H9).
- New algorithm papers most directly applicable to Qwen4 + our harness:
  **Kascade (H1)**, **FlexiCache (H2)**, **Callo (H3)**, **TurboQuant/Kitty
  (H5)**, and **SonicMoE/TritonMoE/GC-MoE/BR-MoE (H7)**.
