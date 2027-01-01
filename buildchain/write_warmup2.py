from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

anchor = "### Clean-build validation (diagnostics stripped)"
i = s.index(anchor)
add = '''### Dense warm-up, second implementation: quality fixed, speed not (2026-12-12)

Moved the decision out of the kernel dispatcher (where prefill/decode could not
be told apart) into the **model graph**, where `build_layer_attn` has the
ubatch's host positions:

- `QSA_WARMUP_D=D` records the prompt end from any ubatch with `n_tokens > 1`,
  then marks decode steps `pos - prompt_end < D` as warm;
- the QSA layer keeps building its selection (the indexer's `cpy_k` and pooled
  scatter are graph side effects and must run every token — skipping them
  crashes with `GGML_ASSERT(buffer)`), but attention is called through
  `build_attn_mha(..., nullptr mask, n_kv_max = 0)`, i.e. the dense path.

Result at 99K, 6 facts, `QSA_LOCAL=0`, `QSA_WARMUP_D=8`, 3 reps:

| arm / setting | recall | decode |
|---|---|---|
| dense | 6/6 ×3 | 11.0–11.3 tok/s |
| QSA, no warm-up | 0/6 ×3 | 49.5–49.7 tok/s |
| **QSA + warm-up 8** | **6/6 ×3** | **12.5–12.7 tok/s** |

So the **mechanism-driven fix works**: with exact attention for the first
generated tokens the model takes the `document` branch and answers correctly and
coherently in all three reps — the first setting that fixes the gap without
relying on the `QSA_LOCAL` tie-breaker.

The cost is wrong, though: 12.5 tok/s is close to full-dense rather than "8 dense
tokens then sparse". The decision is made at **graph-build** time and the
decode graph is reused across steps (the KV view length only changes every 256
cells), so the warm-up flag is frozen instead of advancing per token. Fixing
that needs the flag to be per-ubatch rather than per-graph — e.g. rebuild the
decision from a small input tensor the model updates each step, or key the
attention dispatch on the runtime position instead of a build-time constant.

'''
s = s[:i] + add + s[i:]
p.write_text(s, encoding="utf-8")
print("warm-up v2 recorded")
