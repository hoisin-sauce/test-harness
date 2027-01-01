# Decode levers after QSA: what to try, and how to bound it (2026-12-14)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


## Where decode time goes (measured)

| context | dense decode | QSA decode | irreducible |
|---:|---:|---:|---:|
| 16K | ~17 ms/token | ~17 ms/token | ~17 ms (model work) |
| 99K | 88.5 ms/token | 21.8 ms/token | ~17 ms + ~4.6 ms QSA |

So at 99K the attention problem is ~solved and the remaining 17 ms is
weight/expert work. The expert share of *prefill* was measured at 18.4 %
(top-k slope), and decode at k=8 runs 8 experts per layer at M≈1–8 rows.

## Experiment 1: fused multi-expert matmul (largest untested lever)

**Where.** `mul_mat_id` dispatch in `ggml/src/ggml-cuda/mmq.cu` /
`ggml-cuda.cu`; the grouped-expert path builds one index list and iterates
experts. At decode the per-expert GEMM is M≈1–8, so each launch is
latency/occupancy-bound, not bandwidth-bound: the whole expert weight stream per
token is ~810 KB (8 experts x 3 mats x 2048x512 at IQ2_XXS) -> ~0.7 GB/s at the
current rate on a ~300 GB/s GPU, i.e. ~400x below the bandwidth roofline.

**What fusion means.** One kernel launch per layer that, for each output element,
streams the weights of all k=8 selected experts against the same activation
vector and accumulates the weighted sum, instead of 8 small GEMMs. Two possible
implementations:

1. *Same-quant fusion* (cheap): keep IQ2_XXS dequant, loop the 8 experts inside
   the kernel with the activation held in shared memory. Expected: removes 7 of
   8 launches and re-reads of the activation; the weight bytes are unchanged.
2. *Quant-aware fusion* (bigger): load the 8 experts' Q8 activation once and
   use dp4a over all of them, interleaving K-tiles from different experts to keep
   the ALUs busy while one expert's weights stream. This is where the
   occupancy/latency win comes from.

**How to bound it before writing it.** Run decode with
`--override-kv qwen4exp.expert_used_count=int:k` at k = 8, 4, 2 at 99K with QSA
on, and fit `t(k) = a + b*k`. `a` is the non-expert floor, `b` the per-expert
cost. A perfectly fused kernel can at best remove the *launch/latency* part of
`b`, not the weight traffic; the achievable range is therefore
`[a + 0.5*b*k, a + b*k]`, and the k-slope tells us whether that range is worth
the kernel work. The prefill-side measurement (18.4 % of prefill at k=8) is the
upper bound on any expert-path change for prefill.

**Risks.** `mul_mat_id` also serves the prefill path (where it is efficient);
the fused kernel must be decode-only (M small) and must keep the expert-index
gather semantics. Correctness oracle: `test-backend-ops -o MUL_MAT_ID` plus
first-token logits against the current build, as used for the QSA work.

## Experiment 2/3: MTP depth and acceptance with QSA on

Every MTP measurement so far used dense attention. Sparse decode slightly
changes the token distribution, so depth 3 may not be optimal at 99K+.
Sweep (decode-only, 96 new tokens, QSA on, 99K):

| # | KV | depth | spec |
|---|---|---|---|
| 1 | q8 | 3 | draft-mtp |
| 2 | q8 | 5 | draft-mtp |
| 3 | f16 | 3 | draft-mtp |
| 4 | f16 | 5 | draft-mtp |
| 5 | q8 | – | none (baseline decode) |

Config: `buildchain/qsa-mtp-kv-sweep.json`, run with `bench_var` against
`build-hip-qsa-bundle` (the production bundle predates the sparse patch).
Metrics to record: decode tok/s, prefill tok/s, acceptance (from the server log
`draft acceptance` line), and wall.

## Cheap check included in the same sweep

q8 vs f16 KV was compared under *dense* attention, where KV bytes dominate. With
QSA the attention reads only ~2–3k rows, so the KV-type gap should shrink or
invert; rows 1 and 3 answer that directly.


## Measured: the expert path is 2.4 % of decode at 99K (2026-12-14)

Clean decode slope at 99K with QSA, no MTP, q8 KV, k = 8/4/2 (1 rep each):

| k | decode tok/s | ms/token |
|---:|---:|---:|
| 8 | 17.03 | 58.7 |
| 4 | 17.29 | 57.8 |
| 2 | 17.37 | 57.6 |

Fit: `t(k) = 57.0 + 0.18·k` ms. At k=8 the routed experts cost **~1.4 ms of
58.7 ms (2.4 %)**. So:

- the fused/persistent multi-expert kernel can save **at most ~1.4 ms/token**;
  at a realistic 50 % recovery that is ~1 % of decode. **Not worth building.**
- the ~57 ms intercept is attention/KV, not expert work. With f16 KV the same
  length measured 21.8 ms/token, so **q8 KV costs ~37 ms/token at 99K even with
  QSA engaged** — the sparse kernel still streams KV rows, and q8's decode cost
  dominates the sparse saving.

Consequence for the harness: q8 KV stays (its context is ~8–10K), and the
expert-kernel idea is closed with a measured reason rather than an estimate.

## Harness-context sweep (queued)

`buildchain/harness-ctx-sweep.json`, 7K prompt, 512-token generations, q8 KV,
against the QSA bundle, 2 reps: MTP-3 × kv-unified, no-MTP × kv-unified, MTP-5,
and MTP-3 with `-b 512`. This is the regime the harness actually runs in, and it
answers whether `--kv-unified` (which the harness never passes) is worth adding
now that MTP is on.


## Harness-context sweep results (7K prompt, 512-token generations, q8 KV, 2 reps)

| config | prefill tok/s | decode tok/s | wall s |
|---|---:|---:|---:|
| MTP-3, no kv-unified (old harness default) | 1052.8 | 117.2 | 10.9 |
| MTP-3 + `--kv-unified` | 1070.0 | 119.3 | 10.8 |
| no MTP, no kv-unified | 1147.5 | **58.7** | 14.7 |
| no MTP + `--kv-unified` | 1146.7 | **58.7** | 14.7 |
| **MTP-5, no kv-unified** | 1105.4 | **128.0** | **10.2** |

Conclusions:

1. **MTP is worth 2× at harness context** (117–128 vs 58.7 tok/s). The old harness
   ran with neither MTP nor kv-unified, i.e. at half the achievable rate.
2. **`--kv-unified` is neutral**, exactly as predicted: at 7K the attention is a
   small fraction of the token, and under MTP the sparse kernel cannot run at all
   (`ne1 = 1 + drafts`). It is *not* worth adding to the harness at this context.
3. **MTP-5 beats MTP-3 by 9 %** (128.0 vs 117.2, wall 10.2 vs 10.9 s) — the
   opposite of the 3K dense-attention measurement, where depth 5 lost on prefill.
   At 7K with a cached prefix, prefill is amortised and the decode gain wins.
   Harness default changed to depth 5 (`HARNESS_DRAFT_N` overrides).
4. The 99K MTP/KV sweep was cancelled because the k-slope run showed q8 KV at
   99K is pathological (58.7 ms/token vs 21.8 with f16), so those configs would
   have measured the KV penalty, not MTP.


## Correction: the model is 11.05 GiB of weights + 10.73 GiB of PLE (2026-12-14)

The 21.8 GiB on disk is **not** weight pressure. Parsed from the GGUF tensor table:

| part | size | resident |
|---|---:|---|
| experts (256 x 41 x 3 tensor) | 9.09 GiB | GPU |
| attention | 0.68 GiB | GPU |
| embed / output | 0.66 GiB | GPU |
| shared FFN | 0.34 GiB | GPU |
| other block tensors | 0.23 GiB | GPU |
| **backbone total** | **11.05 GiB** | **GPU** |
| per_layer_token_embd.weight (1 tensor, 20.48 G elems) | **10.73 GiB** | **host (PLE table)** |
| PLE per-layer caches | 0.04 GiB | GPU |

per_layer_token_embd is consumed by GGML_OP_GET_ROWS (llama-arch.cpp:1233),
i.e. a per-token row gather, so it is read from host memory in small slices and
never needs to be resident.

Measured with the executor alone (ls2a-ls3-repair-repair.log):

    local 11.58 GiB / 15.92 GiB dedicated, non-local 0.26 GiB  -> no weight spill
    decode 58.3 tok/s without MTP (bench: 58.7)                -> zero residency penalty

With the 9B planner also resident:

    executor 7.67 local + 5.70 non-local      (~4 GiB of backbone evicted)
    planner  4.80 local + 1.12 non-local
    decode 45.6 tok/s with MTP-5

Budget: 11.05 + 5.56 = 16.61 GiB of weights, + 0.84 KV (40K q8) + ~0.3 buffers
= ~17.8 GiB against 15.92 GiB -> ~2 GiB over, and WDDM evicts ~4 GiB from the
process that loaded first. So the two-model penalty is real, but it is a ~2 GiB
oversubscription, not the 6.8 GiB the raw disk sizes implied.

-np 2 does not change any of this: weights are loaded once, 
_ctx_seq =
n_ctx / n_seq_max, and the KV total stays 
_ctx (the MTP draft context splits
the same way). So -np 2 -c 32768 costs 0.69 GiB of KV versus 0.84 GiB today,
and buys per-slot prefix caches.


## Harness-context expert slope: k=4 wins (2026-12-14)

7K prompt, 512-token generations, MTP-5, q8 KV, `--override-kv
qwen4exp.expert_used_count`, 2 reps:

| experts (k) | prefill tok/s | decode tok/s | wall s |
|---:|---:|---:|---:|
| 8 | 1021.2 | 126.9 | 10.8 |
| **4** | **1254.8** | **139.5** | **9.1** |
| 2 | 1359.5 | 125.8 | 9.2 |

At the harness's context (unlike the earlier 99K measurement, which q8 KV
swamped) the expert path is **not** flat: k=4 is +10 % decode over k=8 and
+13 % prefill. k=2 is *slower* than k=4, so the non-monotonicity is draft
acceptance, not expert cost - fewer experts change the output distribution and
therefore the MTP accept rate.

Consequence: per-expert cost is real at this context, so a fused/persistent
expert kernel has a genuine target of up to ~10 %, and top-k 4 is a cheaper way
to the same 10 % **if** quality holds (it halves expert capacity, so it is a
model-quality trade, not a free win).

## v13: visible and hidden still fail on the same two tests

| gate | result |
|---|---|
| plan_valid | true (model-driven, 9B planner) |
| final visible | exit 1 - `test_prefix_invalidation_removes_source_rows` |
| final hidden | exit 1 - `test_prefix_invalidation_scope` |
| phase 1 | `test_cache_api`: "ResearchCache.invalidate missing" |

Root cause: the task's **visible test file was never in the cached prefix**
(`required_files` lists only `cache.py` and `pipeline.py`), so the executor never
saw the contract line `invalidate(prefix) must match the stored source`. It wrote
an `invalidate` from the method name alone and got the semantics wrong, phase
after phase.

Fixes applied:

1. `pack_list()` now appends the task's visible tests to the cached prefix
   (+~900 tokens, once per phase; `prompt_n` 7,136 -> ~8,000 on the first call,
   every later call still ~200-450).
2. the per-phase repair hint now quotes the failing visible test's source, with
   an allowlist (`VISIBLE_TESTS`) so hidden tests can never leak;
3. `repair_once` now starts the server with MTP (it ran at 58.3 tok/s instead of
   ~128 because `mtp` was never passed).

## Residency, measured with the planner co-resident

`harness-residency.json`, 7K prompt, 512 tokens, MTP-5, q8, 2 reps:

| arm | decode tok/s | vs alone |
|---|---:|---:|
| executor alone, depth 5 | **128.1** | - |
| executor + 9B planner resident (ngl 99) | 59.6 | **-53 %** |
| executor + 9B planner capped at 12 layers | 74.2 | -42 % |
| executor alone, draft depth 8 | 128.7 | +0.5 % |
| executor alone, draft depth 12 | 124.8 | -2.6 % |
| capped planner + depth 8 | 79.4 | -38 % |

**Co-residency costs 2.15x decode.** This is the controlled version of the
in-harness observation (45.6 tok/s under the same two-model shape), and it means
every second the 9B sits on the GPU is paid by the executor. The planner is only
needed for ~2 calls of ~270 tokens per phase, so the fix is either to cap its
GPU layers or not to load it at all (`HARNESS_PLANNER=self`, one Qwen4 copy with
`-np 2`).


Three conclusions from the same sweep:

1. **Capping the planner is not a fix.** `-ngl 12` recovers only 59.6 -> 74.2 tok/s
   (still -42 %). The 9B's weights and its KV keep enough of the pool busy that
   the executor never gets its backbone back. The only real fix is not loading a
   second model, i.e. `HARNESS_PLANNER=self` (one Qwen4 copy, `-np 2`).
2. **Draft depth 5 is already optimal.** Depth 8 is 128.7 (noise), depth 12 is
   124.8. With 92-95 % acceptance at depth 5 there is nothing left to win.
3. `-np 2` starts cleanly with MTP in this build: `n_slots = 2,
   n_ctx_slot = 20480` and the MTP draft context is created.

## Fused MoE kernel: the first thing to measure is the ceiling, not the kernel

The decode `MUL_MAT_ID` path is **already fused at the graph level**:
`ggml_cuda_mul_mat_id` dispatches to `ggml_cuda_mul_mat_vec_q` with `ids` when
`ne2 <= get_mmvq_mmid_max_batch(...)`, so decode runs `mul_mat_vec_q_moe`
(mmvq.cu:997), one launch per (layer, mat), with `blockIdx.y` selecting the
expert and `threadIdx.y` selecting the token. The host-side per-expert launch
loop in ggml-cuda.cu:2431 is only the fallback for shapes that need a sync.

So the remaining opportunity is narrower than "write one kernel": it is
*per-token weight re-reads* (every token warp issues its own loads of the same
expert row) plus the separate `mul` + `sum_rows` that applies the routing
weights.

Measurement plan (queued as `moe-slope-nomtp`, job-dff66258):

| arm | why |
|---|---|
| k = 8 / 4 / 2 / 1, **MTP off** | removes the draft-acceptance confound that made the earlier k-slope non-monotonic, so the slope is the true per-expert cost |

`slope x 8` is the hard ceiling for any expert-kernel work. If k=1 is not
materially faster than k=8, the kernel cannot pay for itself no matter how it is
written, and the effort should go to residency and top-k instead.

A diagnostic ablation switch exists for the next round:
`GGML_CUDA_MOE_ABLATE=1` zeroes the MoE output inside `ggml_cuda_mul_mat_id`
(ggml-cuda.cu, `[TAG_MOE_ABLATE]`). It produces garbage tokens, so it is only
usable with MTP off and is not part of any shipped path.


## Why a fused multi-expert kernel has no work to fuse (code evidence)

`mul_mat_vec_q_moe` (mmvq.cu:997) is already the fused decode MoE kernel: one
launch per (layer, mat), `blockIdx.y` = the slot index in the top-k list,
`threadIdx.y` = token, and the expert is looked up **per (token, slot)**:

```c
// mmvq.cu:1058
const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
```

Because `ids` is `[n_expert_used, n_tokens]`, six tokens with top-8 touch up to
48 **different** experts (256 available), so two tokens almost never read the
same expert row. That kills the standard fused-kernel argument, which is
"load the weight tile once and apply it to N activations": there is no N. The
only redundancy left is per-expert streaming itself, and that is exactly what
the k-slope measures.

The earlier host-side launch loop (ggml-cuda.cu:2431) is only the fallback for
shapes needing a device-to-host id copy; decode never reaches it.

So the honest ceiling for expert-kernel work is the k-cost measured with MTP
off (job-dff66258), not an estimate from launch counts.


## MoE decode kernel: rows_per_block is neutral; draft depth 8 is +4 %

3-rep confirmation, one job, same bundle, interleaved arms
(`moe-rpb-confirm`, 7K prompt, 512-token generations, MTP, q8 KV):

| arm | decode tok/s | sd |
|---|---:|---:|
| rows_per_block 4 (default) | 128.4 | 0.40 |
| rows_per_block 2 (upstream) | 128.4 | 0.83 |
| rows_per_block 8 | 128.2 | 0.15 |
| **rows_per_block 4, draft depth 8** | **133.7** | 0.50 |

`rows_per_block` makes no difference within noise. The earlier
`rpb4 = 131.4` reading came from a 2-rep sweep where that arm ran fourth; it
does not replicate. The runtime knob stays for experiments, but the RDNA4
default is reverted to 2 because a neutral change is not worth the extra
template instantiations.

**Draft depth 8 is real: 133.7 vs 128.4, +4.1 % with sd 0.5.** The earlier
2-rep residency sweep showed depth 8 as 128.7 vs 128.1 and I called it noise;
with 3 reps and a within-job control it is a genuine gain. Speculative decoding
is verified exactly, so a deeper draft changes speed only, never the output.
Harness default moves from 5 to 8 (`HARNESS_DRAFT_N` overrides).

### Measurement lesson

Two 2-rep sweeps disagreed with the 3-rep run. At this noise level (sd 0.2-0.8
tok/s) any arm that differs by under ~1.5 tok/s needs 3 reps and an in-job
control before it is believed; run order alone was worth ~3 tok/s.


## Confidence gating (--spec-draft-p-min) is a net loss on this workload

3 reps, depth 8, 7K prompt, 512-token generations:

| p_min | decode tok/s | sd |
|---:|---:|---:|
| 0.0 | **130.5** | 0.67 |
| 0.5 | 125.9 | 0.28 |
| 0.8 | 120.8 | 10.37 |

Stopping the draft early when the head is unsure costs more than the verifies it
saves: the tokens it refuses to draft are mostly accepted anyway, and each lost
token costs a full step. So the adaptive switch is **rejected** as a global
setting.

It may still be right for the low-acceptance turns specifically - the planner
JSON runs at acceptance 0.305 and mean len 3.44 - which is why the per-request
field matters: `speculative.p_min` and `speculative.n_max` can be set per call,
so acts keep p_min 0 and JSON turns can use a shallow draft without touching the
global setting.


## Per-request draft depth: verified live (four independent checks)

Probe on the patched bundle, one prompt, identical model and settings:

| request | accepted length | decode tok/s |
|---|---:|---:|
| `speculative.n_max = 3` | **3.92** | 110.3 |
| `speculative.n_max = 8` | **8.50** | 127.2 |
| absent (server default 8) | **8.50** | 122.6 |
| `speculative.n_max = -1` | rejected, **HTTP 400** | - |

- the value changes the accepted length exactly as asked (3.92 means 3 drafts
  plus the sampled token);
- absent matches explicit 8 to the decimal, so nothing leaks between requests;
- the 400 on -1 proves the field is registered and its hard limit enforced - the
  check that would have caught both earlier mistakes, where an unknown key is
  simply ignored;
- the rate difference (110 vs 127) is a consequence of the shorter accepted
  length, not overhead.

Wiring in the harness (`HARNESS_JSON_DRAFT_N=3`), confirmed by stubbing the
server and reading the request bodies:

    plan-phases  n_max=3   n_predict=2000
    plan-phases  n_max=3   n_predict=2000   (retry)
    survey       n_max=3   n_predict=400
    phase-plan   n_max=3   n_predict=1400
    act          n_max=-   n_predict=2500   (server default 8)
    repair       n_max=-   n_predict=2500

JSON turns accept ~3.4 tokens per step at depth 8, so a depth-3 draft there
wastes less verification; edit turns keep the full depth where acceptance is
0.85-0.98.


## Decode-weighted op attribution (primed prefix, 128 tokens, MTP off)

`ops-decode.csv`: 189,401 op dispatches, 14,802 ms of measured GPU time, graph
capture off (it has to be, for per-op events).

| op | total ms | share |
|---|---:|---:|
| MUL_MAT (dense) | 9,622 | **65.0 %** |
| MUL_MAT_ID (MoE) | 2,996 | **20.2 %** |
| FLASH_ATTN_EXT | 322 | 2.2 % |
| CONCAT | 260 | 1.8 % |
| UNARY (norm/silu) | 256 | 1.7 % |
| ADD | 219 | 1.5 % |
| SCALE | 142 | 1.0 % |
| MUL | 130 | 0.9 % |
| SET_ROWS | 125 | 0.8 % |
| TOP_K (routing) | 105 | 0.7 % |
| DSV4_HC_PRE | 101 | 0.7 % |
| CONT | 94 | 0.6 % |

Three conclusions:

1. **Dense projections are the cost, not the experts.** 65 % of decode GPU time
   is the per-layer dense matvecs: QKV, attention output, the shared FFN and the
   router. The MoE kernels are 20 % here, and the k-slope bounds what removing
   them can buy at 10 % of throughput. Both say the same thing: there is no large
   win left in the expert path.
2. **Attention is 2.2 %.** At 7k context with 2 KV heads it is not worth
   attacking. KV q4_0 is now closed as pointless rather than merely risky.
3. **~1,480 op dispatches per token** (189k over 128 tokens). That is why graph
   capture matters more than any single kernel: the graph build replays them,
   the instrumented build pays for each one. It also explains why deeper drafting
   is the only cheap way left to improve throughput - it amortises that fixed
   per-step cost over more accepted tokens.

The per-op numbers include ~1-2 us of HIP event overhead each, so small ops are
inflated. The two big shares (65 / 20) are well above that noise floor and are
consistent with the k-slope measurement, so they are safe to act on.


## Full diagnostic sweep (same night, after the decode attribution)

Three benches, 3 reps each, depth 8, 7K prompt, 512-token generations, 28k-char
corpus. Each arm is interleaved inside its job, so the comparison is within-run.

| job | arms | question |
|---|---|---|
| `diag-engine-sweep` | ub 256 (baseline), ub 128, ub 512, b 4096, KV q4_0 | does the ubatch or KV format matter at depth 8? |
| `diag-runtime-sweep` | mmap (baseline), mlock, mmap+mlock, graph chunk 4096, chunk 4096 + GRAPH_OPT | does host-memory residency or graph chunking matter? |
| `diag-mmq-vs-mmvq` | MMVQ cap 4 (baseline) vs cap 2 (forces MMQ at 4-token batches) | is the fused MMVQ kernel better than MMQ for MoE at 4 tokens? |

Reference from the same bench family: depth 8 = 133.7 +/- 0.5 tok/s, depth 5 =
128.4 +/- 0.4, and the noise floor is sd 0.2-0.8, so only differences above
~2 % count.

Expected outcomes, stated before the data arrives:

- ub 128/512: likely neutral, since decode batches are 1/2/4 tokens;
- b 4096: neutral, batch size does not bind at these token counts;
- KV q4_0: small gain at most (attention measured at 2.2 % of decode), and a
  quality risk, so it would need a win to be considered;
- mlock: possible small gain if the host-resident PLE table is being paged;
- graph chunk 4096: small gain if the 512-node chunking produces 2-3 graphExec
  launches per step;
- MMQ at 4 tokens: unknown, which is why it is being measured.


## Diagnostic sweep results

### Engine (ub / b / KV), depth 8, 3 reps

| arm | mean | sd | per-rep |
|---|---:|---:|---|
| ub 256, b 8192 (baseline, ran first) | 90.6 | 54.7 | 113.4, **28.2**, 130.2 |
| ub 128 | 129.9 | 1.5 | - |
| ub 512 | 121.0 | 12.6 | - |
| b 4096 | 136.1 | 2.1 | 133.7, 136.9, 137.7 |
| KV q4_0 | 135.8 | 0.4 | - |

The baseline arm is contaminated: one rep ran at **28.2 tok/s** against 113 and
130 for the other two. The arms also ran in sequence and show a warm-up trend
(first ~113-130, last two 135.8-136.1), so this job cannot separate the arms.
What it does establish is the stable figure: the last two arms sit at 135.8-136.1
with sd under 2.1, consistent with the 133.7 reference.

Nothing here beats the current configuration by more than noise, and KV q4_0 buys
nothing even though it costs quality - which is expected, because attention is
2.2 % of decode.

### Runtime knobs, depth 8, 3 reps (ran warm, so trustworthy)

| arm | mean | sd |
|---|---:|---:|
| mmap (baseline) | 135.8 | 0.22 |
| mlock | 136.2 | 0.22 |
| mmap + mlock | 136.3 | 0.62 |
| graph chunk 4096 | 135.8 | 1.06 |
| chunk 4096 + GRAPH_OPT=1 | 135.8 | 0.17 |

All within 0.4 %. Two hypotheses die here:

- **the host-resident PLE table is not being paged**: `mlock` and `mmap+mlock` are
  identical to mmap, so the 10.73 GiB table is not costing us anything at decode;
- **512-node graph chunking is not costing us**: capturing the whole step in one
  executable changes nothing.

### Methodology lesson

Arm order matters at this scale. The first arm of a job paid a warm-up penalty
(113 then 130 tok/s where later arms hold 136), and one rep stalled outright at
28 tok/s, probably the same disk/GPU hiccup seen elsewhere tonight. `bench_var`
now reports the median alongside the mean, and any sweep whose first arm looks
slow should be read from the later arms or re-run with a discarded warm-up.


### MMQ vs MMVQ for MoE at 4-token batches: neutral

Depth 8, 3 reps, RDNA4 IQ2_XXS cap lowered from 4 to 2 so that 4-token batches go
to MMQ. The debug line confirms the switch: `[moe] tokens=4 cap=2 path=mmq`.

| run | arm order | MMVQ (cap 4) | MMQ (cap 2) |
|---|---|---:|---:|
| 1 | mvq first | 129.4 (sd 1.3) | **132.7** (sd 1.4) |
| 2 | mmq first | 129.9 (sd 1.8) | 130.1 (sd 0.15) |

Run 1 looked like +2.6 % for MMQ. Reversing the order erased it: 129.9 vs 130.1.
Both arms are ~130 in run 2 and the runtime sweep measured ~136 for the same
baseline minutes earlier, so **job-to-job variance is +-4 %** and the apparent win
was warm-up, not the kernel.

Conclusion: no reason to change the cap. The fused MMVQ kernel is as fast as MMQ
for the MoE at the verify batch sizes the harness produces (1, 2, 4 tokens).

### Where the diagnostics leave the engine

| lever | result |
|---|---|
| ub 128 / 512 | no gain (warm-up artefact in the first arm) |
| b 4096 | 136.1 vs 135.8 baseline, noise |
| KV q4_0 | 135.8 vs 135.8, no gain; quality cost |
| mlock / mmap+mlock | 136.2 / 136.3 vs 135.8, no gain (PLE not paged) |
| graph chunk 4096, GRAPH_OPT | 135.8 vs 135.8, no gain |
| MMQ vs MMVQ at 4 tokens | 129.9 vs 130.1 reversed, no gain |

The serving configuration is at a local optimum: every knob that could be turned
without changing the model has now been measured and none moves decode by more
than the +-4 % job-to-job noise.

Measurement note for anything further: because job-level variance is larger than
the effects being chased, arms must be interleaved across repeats (round-robin),
not run all reps of one arm then the next. `bench_var.py` currently does the
latter and should be changed before the next sweep.
