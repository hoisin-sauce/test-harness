from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

anchor = "### Clean-build validation (diagnostics stripped)"
i = s.index(anchor)
add = '''### Dense warm-up attempt (2026-12-12) — implemented, not yet effective

Following the near-tie mechanism, `QSA_WARMUP=N` was added in
`ggml_cuda_flash_attn_ext_tile_shall_use_sparse`: keep full attention for the
first N sparse-decision calls after prefill, then switch to sparse. The idea is
to choose the first tokens exactly (cost ≈ N/41 × 88 ms ≈ 0.7 s for 8 tokens
against a 162 s prefill) and avoid the template-attractor branch.

Result of three attempts to expire the window:

| counter signal | run | outcome |
|---|---|---|
| `n_kv` changed between calls | `QSA_WARMUP=8` | 6/6, 6/6, 6/6 but **11.28 tok/s = fully dense**, warm-up never expired |
| `Q->ne[1] > 1` resets | `QSA_WARMUP=328` | same: 6/6, **11.31 tok/s**, fully dense |
| `n_kv` change resets, call counter | `QSA_WARMUP=400` | same: 6/6, **11.27 tok/s**, fully dense |

So at the dispatch level in this build the two signals do not separate prefill
from decode: `n_kv` is padded to 256 cells (it does not change per token), and
`Q->ne[1] == 2` occurs in both prefill chunks and the MTP layer, which resets
any call counter every token. Every "warm-up" run therefore measured **dense
attention**, which is why it scores 6/6 — that is the ceiling of the fix, not
evidence that sparse-with-warm-up works.

The fix itself is still the best mechanistic candidate; what it needs is a
reliable "decode step index" at the attention op. The model graph knows it
(`inp_pos` during `build_attn_qsa`), so the correct implementation is to carry
the step (or "dense until generated token D") in the op params rather than
inferring it in the kernel dispatcher. That is the next concrete task; the
current `QSA_WARMUP` switch is env-gated and inert unless set.

'''
s = s[:i] + add + s[i:]
p.write_text(s, encoding="utf-8")
print("warm-up attempt recorded")
