from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s += """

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
"""
p.write_text(s, encoding="utf-8")
print("recorded the ids-layout finding")
