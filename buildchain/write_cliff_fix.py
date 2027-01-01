from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

anchor = "### Clean-build validation (diagnostics stripped)"
i = s.index(anchor)
add = '''### The 118K "cliff" was the warm-up share, not the kernel (2026-12-12, corrected)

Bisect with `QSA_WARMUP_D=6`, `n_predict=64`:

| prompt tokens | QSA decode |
|---:|---:|
| 111,772 | 36.4 tok/s |
| 113,770 | 35.8 |
| 115,901 | 36.4 |
| 118,656 | 14.0–14.7 |

Flat at ~36 tok/s, then a step at 118K — but the 118K runs returned answers like
`</parameter> |`, i.e. the model **stopped after one or two tokens**. With
`QSA_WARMUP_D=6` those one or two tokens are *all* warm-up (dense), so the
reported decode rate is the dense rate, not the sparse rate.

Direct test at 118,656 tokens with the warm-up off (`QSA_WARMUP_D=0`,
`QSA_LOCAL=0`, `n_predict=64`):

| measurement | value |
|---|---|
| decode | **46.28 tok/s (21.61 ms/token)** |
| dense decode, same length | 9.3 tok/s |
| speed-up | **≈5×** |
| recall | 5/6 (truncated by `n_predict=64`) |

So the sparse path is **not** slower at 118K: it runs at 21.6 ms/token, the same
as at 99K (21.8). Both the "1.6×" and the "2.5× cliff" were artefacts of
measuring a 1–2-token generation whose entire window was the 6-token dense
warm-up. This supersedes the cliff section above.

Corrected long-context claim:

- **QSA speed: 4–5× dense decode from 16K to 118K** when measured over enough
  generated tokens (99K 45.9 tok/s, 118K 46.3 tok/s, dense 11.3 / 9.3).
- **Warm-up cost is bounded** at 6 dense tokens (~0.5 s); it only distorts the
  *rate* when generation is shorter than that, which is the degenerate case.
- **Quality at 118K**: with the warm-up off the model answered 5/6 (truncated);
  with it on, one run stopped immediately. At this length the model's behaviour
  is unstable for both arms, so quality parity there remains "both unreliable",
  not a QSA regression.

'''
s = s[:i] + add + s[i:]
p.write_text(s, encoding="utf-8")
print("118K cliff correction recorded")
