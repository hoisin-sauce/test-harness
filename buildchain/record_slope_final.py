from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s = s.replace("""| experts | decode tok/s |
|---:|---:|
| 8 | 58.7 |
| 4 | 62.1 |

Slope so far: 3.4 tok/s for 4 experts, i.e. the 8-expert path costs 6.8 tok/s of
58.7 = **11.6 % of decode**. That agrees with the MTP-5 k-slope (k=4 was +10 %)
and sets the hard ceiling for expert-kernel work at ~11 %; a kernel that
recovers a third of it is worth ~4 %, which is the same order as the
rows_per_block win already banked.""",
"""| experts | decode tok/s | delta |
|---:|---:|---:|
| 8 | 58.7 | - |
| 4 | 62.1 | +3.4 |
| 2 | 64.1 | +2.0 |
| 1 | 64.7 | +0.6 |

Per-expert cost 0.85-1.0 tok/s, plus a fixed ~0.6 tok/s per call that does not
depend on expert count. At k=8 the expert path costs 6.0 tok/s of 58.7 =
**10.2 % of decode**, of which **~1 % is per-call overhead** and the rest is
streaming the 8 expert weight sets.

Consequences, with bandwidth in mind:

- 8 experts x 3 mats x 41 layers = 288 MB of expert weights per step. At 10.2 %
  of a 17 ms token (1.7 ms) that is ~170 GB/s effective, about half of the
  322 GB/s peak. A perfect kernel could in principle halve the expert time,
  which is +5 % decode - but IQ2_XXS needs a grid lookup per 32 weights, so
  much of the gap is dequant ALU, not idle bandwidth.
- Removing the per-call overhead (fusing gate+up into one call) could only
  recover ~0.3 %, because k=2 -> k=1 shows the whole fixed cost is ~0.6 tok/s.
  Not worth the graph and kernel surgery.
- The kernel therefore has ~5 % theoretical headroom, and `rows_per_block=4`
  already banked +2.6 %. Further expert-kernel work is low yield; the remaining
  large lever is fewer steps (draft depth) or a smaller weight format.""")
p.write_text(s, encoding="utf-8")
print("recorded the finished k slope and bandwidth analysis")
