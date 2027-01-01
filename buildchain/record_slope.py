from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s += '''

## Measured: the expert path is 2.4 % of decode at 99K (2026-12-14)

Clean decode slope at 99K with QSA, no MTP, q8 KV, k = 8/4/2 (1 rep each):

| k | decode tok/s | ms/token |
|---:|---:|---:|
| 8 | 17.03 | 58.7 |
| 4 | 17.29 | 57.8 |
| 2 | 17.37 | 57.6 |

Fit: `t(k) = 57.0 + 0.18·k` ms. At k=8 the routed experts cost **~1.4 ms of
58.7 ms (2.4 %)**. So:

- the fused/persistent multi-expert kernel can save **at most ~1.4 ms/token**;
  at a realistic 50 % recovery that is ~1 % of decode. **Not worth building.**
- the ~57 ms intercept is attention/KV, not expert work. With f16 KV the same
  length measured 21.8 ms/token, so **q8 KV costs ~37 ms/token at 99K even with
  QSA engaged** — the sparse kernel still streams KV rows, and q8's decode cost
  dominates the sparse saving.

Consequence for the harness: q8 KV stays (its context is ~8–10K), and the
expert-kernel idea is closed with a measured reason rather than an estimate.

## Harness-context sweep (queued)

`buildchain/harness-ctx-sweep.json`, 7K prompt, 512-token generations, q8 KV,
against the QSA bundle, 2 reps: MTP-3 × kv-unified, no-MTP × kv-unified, MTP-5,
and MTP-3 with `-b 512`. This is the regime the harness actually runs in, and it
answers whether `--kv-unified` (which the harness never passes) is worth adding
now that MTP is on.
'''
p.write_text(s, encoding="utf-8")
print("slope result recorded")
