import io
from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")
start = s.index("### Recall: QSA matches dense up to")
end = s.index("### Measurement protocol (2026-12-12)")
new = '''### Recall and parity: QSA == dense when the window is right (2026-12-12)

`tools/qsa_recall.py`: code-filled context with six `PROJECT=<code>` needles at
fixed depths, asked for in one answer; 256 output tokens (96 truncated the
answers and made the scores noise); scored tolerantly (code within ±120 chars
of the name). Dense arm = same binary with `GGML_QSA_DENSE=1`.

| Prompt tokens | dense | QSA (no window) | QSA `QSA_LOCAL=1024` | decode dense -> QSA |
|---:|---|---|---|---:|
| 16,085 | 6/6 | 6/6 | **6/6** | 55.8 -> 58.2 |
| 44,059 | 6/6 | 6/6 | **6/6** | 19.4 -> 45.9 (2.4x) |
| 51,389 | **0/6** | 0/6 | - | 17.5 -> 48.4 |
| 98,848 | **6/6** | **0/6** (degenerate) | **6/6, twice** | 10.7 -> 48.0 (4.5x) |

Two corrections to the earlier write-up, both measured on one build:

1. **51K is not a QSA failure.** Dense fails the same task identically at
   51,389 tokens (continues the document). Repeated twice. The earlier "dense
   6/6 at 51K" came from a different build/session and does not reproduce, so
   51K is a model/prompt effect and is excluded from the comparison.
2. **The sparse path is numerically exact, at every length.** First-decode-step
   logprobs (`tools/qsa_logits.py`, temperature 0, top-8 logprobs) are
   **bit-identical** between dense and QSA at 5,031 / 44,059 / 47,487 / 51,389 /
   98,848 tokens: `max_abs_dlogp = 0.0`, same top-1 id and value.

So the defect is **multi-step**, not per-step: at 98,848 tokens QSA degenerates
after the first tokens (repeats `</s>` or chat-template markup) while dense
answers 6/6. A guaranteed recent window fixes it, and the window size matters:

| `QSA_LOCAL` at 99K | result |
|---:|---|
| 0 | 0/6, degenerate |
| 512 | 0/6, degenerate |
| **1024** | **6/6** (reproduced twice) |
| **1536** | **6/6** |
| 2048 | 0/6, degenerate |

Non-monotonic in the window size, so 1024 is a measured working point, not a
derived optimum; the mechanism is recorded as an open tuning question.

### Local window: implementation (verified in the mask)

`QSA_LOCAL=W` appends the W cells ending at each token's own KV cell to the
selected list: host-filled `local_idxs` input (`I32 [W, n_tokens]`, filled from
`k_idxs` in `set_input`), `n_sel += W` so the compaction cannot truncate them,
and the extra list is concatenated to `tail_idxs` before `ggml_top_k_mask`.
Verified in the actual mask with a one-shot readback:

```
QSA_MASK vis=2384 first=0 last=51389 last512=446   (W=512, model prompt)
QSA_MASK vis=2048 first=49342 last=51389           (top_k=4 + W=2048 = pure window)
```

`last512=446` is exactly the overlap of `[kid-511, kid]` with the last 512
cells, i.e. the window really is in the mask. Cost is W extra gathered rows
(1024 of 2048 top-k cells = +50% list, still 4.5x faster than dense at 99K).

Diagnostics used (temporary, in `fattn.cu` / `fattn-common.cuh`): `QSA_IDX`
(count/first/last/last512 after compaction) and `QSA_MASK` (finite-cell
statistics of the mask row). They sync the stream a handful of times, so a
final timing run must be taken with them compiled out.

'''
p.write_text(s[:start] + new + s[end:], encoding="utf-8")
print("rewrote", end - start, "chars ->", len(new))
