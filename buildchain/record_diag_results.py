from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\docs\plans\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s += """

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
"""
p.write_text(s, encoding="utf-8")
print("recorded engine + runtime sweep results")
