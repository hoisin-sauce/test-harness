from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

start = s.index("| `QSA_LOCAL` at 99K | result |")
end = s.index("### Local window: implementation (verified in the mask)")
new = '''Window sweep at 98,848 tokens, 2 reps for the decisive values, with the
visible-set size read back from the compaction (`QSA_IDX_STATS`, `count`):

| `QSA_LOCAL` W | list cap = 2051+W | visible cells (measured) | result |
|---:|---:|---|---|
| 0 | 2,051 | ~2,050 | 0/6, 0/6 |
| 512 | 2,563 | 2,441 / 2,516 | 0/6, 0/6 |
| **640** | 2,691 | 2,533 / 2,644 | **6/6, 6/6** |
| **768** | 2,819 | 2,648 / 2,772 | **6/6, 6/6** |
| **896** | 2,947 | 2,752 / 2,900 | **6/6, 6/6** |
| **1024** | 3,075 | (not sampled) | **6/6, 6/6** |
| **1280** | 3,331 | 3,124 / 3,284 | **6/6, 6/6** |
| **1536** | 3,587 | (not sampled) | **6/6** |
| 2048 | 4,099 | 3,884 / 4,052 | 0/6, 0/6 |

Reading the table: success forms a **band** of visible-set sizes, roughly
2,533–3,284 cells; below it (≤2,516) and above it (≥3,884) the model degenerates
deterministically. This is consistent with the "visible set vs trained sparsity
pattern" hypothesis, but it does **not** prove size is causal: 2,516 fails while
2,533 passes — a 17-cell gap, far too narrow to be a threshold. The honest
statement is that the outcome depends on the specific selected cells as much as
on their count, and the passing band (W = 640…1536, centred on 1024) is the
operating range.

Failures are deterministic, not sampling noise: every failing value was run
twice with the same degenerate output (`</s>` or template repetition).

### Clean-build validation (diagnostics stripped)

The tree now carries only: the `#ifndef GCN` guard removal, the AMD sparse
enablement + decode-only guard, `GGML_QSA_DENSE` (silent A/B switch), the
`kv_rows` AMD tile, and the `QSA_LOCAL` window. All `QSA_PATH` / `QSA_PF` /
`QSA_SP_CALLS` / `QSA_STATS` / `QSA_REJ` / `QSA_NE1_HIST` instrumentation and the
union-prefill experiment are gone (`BUILD_OK`, 0 markers, 0 diagnostic lines in
the run logs).

Repo QA, 2 reps, 100,188 tokens, clean binary:

| arm | rep 0 | rep 1 | decode |
|---|---|---|---|
| dense | 3/3 | 3/3 | 11.07 / 11.08 tok/s |
| **QSA `QSA_LOCAL=1024`** | **3/3** | **3/3** | **46.19 / 46.96 tok/s** |

Timing, 98,671 tokens, interleaved, two passes, clean binary:

| arm | prefill | decode |
|---|---:|---:|
| dense | 706.3 / 743.9 tok/s | 11.28 / 11.30 tok/s |
| **QSA** | 700.9 / 744.0 tok/s | **47.32 / 47.35 tok/s** |

**4.2× decode with identical answers, on the stripped build.**

'''
p.write_text(s[:start] + new + s[end:], encoding="utf-8")
print("window table + clean validation written")
