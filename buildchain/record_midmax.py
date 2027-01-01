from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s += """

## Kernel finding: MTP-5 was routing decode MoE to MMQ, not the fused MMVQ kernel

The dispatch in `ggml_cuda_mul_mat_id` (ggml-cuda.cu:2380) only takes the fused
per-expert MMVQ kernel when the token count is under an arch+type threshold:

```c
if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
    if (ggml_is_quantized(src0->type)) {
        const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
        if (ne2 <= mmvq_mmid_max) { ggml_cuda_mul_mat_vec_q(...); return; }
    }
}
```

For RDNA4 (gfx1200 = RX 9000, confirmed in common.cuh:86) the table was:

```c
case GGML_TYPE_IQ2_XXS: return 4;   // mmvq.cu, get_mmvq_mmid_max_batch_rdna4
```

`ne2` is the number of tokens in the MUL_MAT_ID output. MTP-5 verifies 1 + 5 = 6
tokens, so **6 > 4: every harness decode step fell through to MMQ**, and only
depth 3 (4 tokens) used the fused MMVQ kernel. `ggml_cuda_should_use_mmq_few`
cannot rescue it: `ggml_cuda_mmq_few_min_ncols` returns 0 unless
`ampere_mma_available(cc)`, which is false on AMD.

Change: `IQ2_XXS: 4 -> 8` for RDNA4 (MMVQ_MAX_BATCH_SIZE is 8), so 6-token
batches stay on `mul_mat_vec_q_moe`. A debug print
(`GGML_CUDA_MOE_DEBUG=1`) reports the chosen path per token count:

    [moe] tokens=6 cap=8 path=mmvq_moe

This also explains why `rows_per_block` sweeps looked flat: at 6 tokens the
tuned kernel was never reached. The rpb sweep is now meaningful, and it runs on
the patched bundle next to the A/B baseline.

Measured context: depth 3 (4 tokens, MMVQ) = 117.2 tok/s, depth 5 (6 tokens,
MMQ) = 128.0, depth 8 (9 tokens, MMQ) = 128.7. The 3 -> 5 gain is consistent
with MMQ being usable at 6 tokens; whether mmvq at 6 beats MMQ at 6 is the
`moe-midmax-sweep` job.
"""
p.write_text(s, encoding="utf-8")
print("recorded MIDMAX finding")
