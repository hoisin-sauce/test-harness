from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

anchor = "### Clean-build validation (diagnostics stripped)"
i = s.index(anchor)
add = '''### Warm-up per ubatch: quality and speed together (2026-12-12)

The frozen flag was a graph-reuse artefact, not a design limit. The context
already supports `LLAMA_GRAPH_REUSE_DISABLE=1`, which rebuilds the graph per
ubatch, so the build-time warm-up decision advances per token and expires after
D tokens. Result at 99K, 6 facts, `QSA_LOCAL=0`, 3 reps:

| setting | recall | decode |
|---|---|---|
| dense | 6/6 ×3 | 11.0–11.3 tok/s |
| QSA, no warm-up | 0/6 ×3 | 49.5–49.7 tok/s |
| QSA + warm-up 8, graph reuse on | 6/6 ×3 | 12.5–12.7 tok/s (frozen) |
| **QSA + warm-up 8, reuse off** | **6/6 ×3** | **43.15 / 43.27 / 43.09 tok/s** |
| **QSA + warm-up 6, reuse off** | **6/6 ×2** | **42.97 / 44.08 tok/s** |

So the quality gap is fixed **and** the sparse rate is retained:
**3.8× dense decode with dense-equal recall**, versus 4.4× for bare sparse.
D=6 matches D=8 in both quality and speed (the divergence is at step 5, so six
dense tokens cover it), which means the remaining 13 % versus bare sparse is
**graph-rebuild overhead**, not the warm-up itself — a separate and recoverable
lever (a runtime warm-up flag would avoid rebuilding graphs at all).

Recommended QSA settings after this work:

```
QSA_LOCAL=0                 # the window heuristic is unnecessary once warm-up exists
QSA_WARMUP_D=6              # exact attention for the first 6 generated tokens
LLAMA_GRAPH_REUSE_DISABLE=1 # makes the warm-up per token (13 % prefill-free cost)
```

'''
s = s[:i] + add + s[i:]
p.write_text(s, encoding="utf-8")
print("combined result recorded")
