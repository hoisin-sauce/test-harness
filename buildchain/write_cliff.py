from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

anchor = "### Clean-build validation (diagnostics stripped)"
i = s.index(anchor)
add = '''### The 4.2× -> 1.6× loss is a cliff in the sparse path, not a share effect (2026-12-12)

Clean binary, `QSA_LOCAL=0`, `QSA_WARMUP_D=6`, same task, decode only:

| prompt tokens | QSA decode | QSA ms/token | dense decode |
|---:|---:|---:|---:|
| 98,848 | 45.9 tok/s | 21.8 | 11.3 |
| 109,774 | 35.1 tok/s | 28.5 | — |
| 118,656 | 14.0–14.7 tok/s | 68–71 | 9.3 |

The dense arm degrades smoothly (88 -> 108 ms/token, +23 % for +20 % context).
The QSA arm jumps **2.5× between 110K and 118K**, and the 118K figure is the same
for `n_predict=64` and `n_predict=256`, so it is not a generation-length or
warm-up artefact.

This **refutes the "non-QSA share grows" explanation**: if the QSA layers'
sparse attention were constant at ~2,051 cells and only the other layers grew,
the QSA arm would track the dense arm's slope (~+20 %), not 2.5×. The threshold
therefore lies inside the sparse path between 110K and 118K — the same shape of
defect as the original `#ifndef GCN` trap: a heuristic that silently changes
kernel behaviour at a size boundary.

Next step (narrow, and the same playbook that paid off before): bisect
112K / 114K / 116K and, at the first slow point, print `parallel_blocks`,
`stream_k`, `blocks_num`, `n_kv_max` and the compaction `count` in
`launch_fattn` for the QSA layers. A stream-K / parallel-block switch or a
list/grid limit at that size is the most likely culprit.

'''
s = s[:i] + add + s[i:]
p.write_text(s, encoding="utf-8")
print("cliff finding recorded")
