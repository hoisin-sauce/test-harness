from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s += '''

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
'''
p.write_text(s, encoding="utf-8")
print("harness-context sweep recorded")
