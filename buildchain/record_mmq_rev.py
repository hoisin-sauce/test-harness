from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\docs\plans\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s += """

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
"""
p.write_text(s, encoding="utf-8")
print("recorded the MMQ reversal and the engine-optimum conclusion")
