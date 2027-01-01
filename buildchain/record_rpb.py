from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\docs\plans\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
start = s.find("## Kernel finding: MTP-5 was routing decode MoE to MMQ")
if start >= 0:
    s = s[:start]
s += """## MoE decode kernel: rows_per_block=4 is worth +2.6 % on gfx1200

Measured at harness shape (7K prompt, 512-token generations, MTP-5, q8 KV, 2 reps):

| arm | decode tok/s |
|---|---:|
| baseline bundle, upstream kernel | 128.1 |
| patched bundle, rows_per_block 2 | 128.9 |
| patched bundle, rows_per_block 1 | 128.7 |
| **patched bundle, rows_per_block 4** | **131.4** |

`mul_mat_vec_q_moe` had `constexpr int rows_per_block = 2; // 2 gives best perf
based on tuning`. The tuning was done on NVIDIA; on this RDNA4 part 4 rows per
block is faster by 2.5-2.6 %. `rows_per_block` is now chosen at runtime: 4 on
RDNA4, 2 elsewhere, `GGML_CUDA_MMVQ_MOE_RPB` overrides (1/2/4/8).

### A hypothesis that the measurement killed

I expected MTP-5 to send 6-token batches through `mul_mat_id` and therefore to
miss the MMVQ kernel on RDNA4 (`get_mmvq_mmid_max_batch_rdna4` returns 4 for
IQ2_XXS) and land on MMQ. The instrumented dispatch says otherwise:

    [moe] tokens=2 cap=4 path=mmvq_moe
    [moe] tokens=1 cap=4 path=mmvq_moe
    [moe] tokens=4 cap=4 path=mmvq_moe

Speculative verification is issued as 1, 2 and 4 token batches, never 6, so the
cap was never hit and raising it to 8 changed nothing (128.1 -> 128.9, within
noise). The change was reverted; the debug print (`GGML_CUDA_MOE_DEBUG=1`)
stays because it is the cheapest way to answer "which kernel ran".

Lesson for further kernel work: the graph does not see one 6-token step. It sees
several small `mul_mat_id` calls per step, which is why per-call overhead and
small-batch efficiency matter more than the theoretical batch size.
"""
p.write_text(s, encoding="utf-8")
print("docs/plans/DECODE_LEVERS.md: corrected the MIDMAX section, recorded rpb=4")
