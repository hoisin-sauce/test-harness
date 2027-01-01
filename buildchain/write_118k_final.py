from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

anchor = "### Clean-build validation (diagnostics stripped)"
i = s.index(anchor)
add = '''### 118K corrected: sparse does run — the earlier "zero launches" was the warm-up (2026-12-12)

The "no sparse at 118K" result was an artifact of the probe, not the kernel: the
runs used `n_predict ≤ 8` with `QSA_WARMUP_D=6`, so **every generated token was
inside the warm-up window**, where attention is deliberately dense and maskless.
A maskless `ne1=1` attention is dispatched to the **VEC** kernel, so the tile
switch (and any sparse launch) is never reached — exactly what the probes
showed. With `n_predict=256` the steady state is reached and sparse launches are
visible again:

```
QSA_SPN n=1..40 ne1=1 n_kv=118784 max=2051
```

Clean binary (all probes stripped, `BUILD_OK`, 0 markers), 118,656 tokens,
6 facts, `QSA_LOCAL=0`, `QSA_WARMUP_D=6`, **2 reps per arm**:

| arm | rep 0 | rep 1 | recall | output |
|---|---:|---:|---|---|
| dense | 9.27 tok/s | 9.24 tok/s | 0/6 | `</parameter> | </function>` |
| **QSA** | **14.69 tok/s** | **14.82 tok/s** | **0/6** | **identical** |

So at 118K:

- **Quality: exact parity** — both arms fail this task identically, so QSA adds
  no dropoff; the model itself is unusable for needle recall at that length.
- **Speed: 1.6×** (14.7 vs 9.3), not the 4× seen at 99K. Sparse is engaged, so
  the narrowing is not a dispatch problem; it is that the non-QSA share of
  decode grows with context while the sparse attention stays fixed at ~2,051
  cells. Decomposing that share (per-layer timing) is the next speed question in
  the >100K regime.

The earlier claim that the dispatch "stops choosing the tile kernel at 118K" is
withdrawn: the picker returns TILE and the sparse kernel runs; the probes simply
had no post-warm-up tokens to observe.

'''
s = s[:i] + add + s[i:]
p.write_text(s, encoding="utf-8")
print("118K corrected result recorded")
