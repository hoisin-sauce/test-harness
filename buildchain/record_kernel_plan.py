from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s = s.replace(
    """| arm | decode tok/s | vs alone |
|---|---:|---:|
| executor alone, depth 5 | 128.1 | - |
| executor + 9B planner resident (ngl 99) | **59.6** | **-53 %** |""",
    """| arm | decode tok/s | vs alone |
|---|---:|---:|
| executor alone, depth 5 | **128.1** | - |
| executor + 9B planner resident (ngl 99) | 59.6 | **-53 %** |
| executor + 9B planner capped at 12 layers | 74.2 | -42 % |
| executor alone, draft depth 8 | 128.7 | +0.5 % |
| executor alone, draft depth 12 | 124.8 | -2.6 % |
| capped planner + depth 8 | 79.4 | -38 % |""")
s += """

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
"""
p.write_text(s, encoding="utf-8")
print("recorded residency sweep + fused-kernel measurement plan")
