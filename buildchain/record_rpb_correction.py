from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\docs\plans\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
start = s.find("## MoE decode kernel: rows_per_block=4 is worth +2.6 % on gfx1200")
if start >= 0:
    s = s[:start]
s += """## MoE decode kernel: rows_per_block is neutral; draft depth 8 is +4 %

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
"""
p.write_text(s, encoding="utf-8")
print("corrected: rpb neutral, depth 8 +4.1%")
