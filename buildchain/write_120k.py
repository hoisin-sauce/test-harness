from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

anchor = "### Clean-build validation (diagnostics stripped)"
i = s.index(anchor)
add = '''### Why the 120K advantage vanished: sparse is never launched there (2026-12-12)

Added a launch counter inside the tile sparse branch and ran both lengths with
the same settings (`QSA_LOCAL=0`, `QSA_WARMUP_D=6`, 6 facts):

| length | sparse launches | decode | recall |
|---:|---|---:|---|
| 98,848 | >40 in the first tokens (counted) | 37.4–46.4 tok/s | 6/6 |
| **118,656** | **0 (first 40 never printed)** | **9.25 tok/s** | 0/6 |

At 118,656 tokens the sparse path is **never selected**, so QSA runs dense: the
decode rate equals the dense arm (9.25 vs 9.34 tok/s) and the output is
identical. The earlier 14.87 tok/s reading for QSA at that length was run noise,
not a 1.6× gain.

So the 4× advantage does not "collapse" at >100K — it **switches off**, because
the kernel dispatcher stops choosing the tile path at that length. The next
instrumentation step is to print `ggml_cuda_get_best_fattn_kernel`'s return value
at 99K vs 118K (TILE vs VEC/MMA/NONE) and find the condition that changes; until
that is done, the honest claim is:

- **QSA speed: 4–4.2× decode up to ~99K** (measured repeatedly, clean build).
- **QSA quality: dense-equal at every length tested**, including 118K where both
  arms fail the task identically — no QSA-specific dropoff.
- **≥118K: no speed advantage today**, because the sparse kernel is not selected.

'''
s = s[:i] + add + s[i:]
p.write_text(s, encoding="utf-8")
print("120K decomposition recorded")
