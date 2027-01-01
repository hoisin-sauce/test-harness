from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s += """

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
"""
p.write_text(s, encoding="utf-8")
print("recorded decode attribution")
