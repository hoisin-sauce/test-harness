from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

anchor = "### Clean-build validation (diagnostics stripped)"
i = s.index(anchor)
add = '''### The 99K QSA gap: mechanism, not a window constant (2026-12-12)

The 6-fact / 99K case separates the arms reproducibly on the clean binary:

| arm | rep 0 | rep 1 | rep 2 | decode |
|---|---|---|---|---|
| dense | 6/6 | 6/6 | 6/6 | 11.0–11.3 tok/s |
| **QSA (W=0)** | **0/6** | **0/6** | **0/6** | 49.5–49.7 tok/s |

Per-token capture (`tools/qsa_logits.py`, `LOGITS_NPREDICT=24`, same prompt,
temperature 0) localises it exactly:

| step | dense | QSA |
|---:|---|---|
| 0–4 | `</` `user` `>` `\\n\\n` `</` | identical tokens; step-1 logprobs bit-identical (`max_abs_dlogp = 0.0`) |
| **5** | **`document`** (logprob −1.4471) | **`assistant`** (logprob −1.4413) |
| 6+ | `>` `\\n\\n` `Assistant` `:` … then `ORION=4817` … | `>` `\\n\\n` `</` `turn` `>` … repeating template tags |

So the failure is **not** a missing instruction at the query step (step 1 is
bit-identical) and **not** a gross selection error: over the first five tokens
the sparse attention's slightly different output flips a genuine near-tie
(`document` vs `assistant`, Δlogp ≈ 0.006 between the two candidates), and the
`assistant` branch leads into a chat-template repetition attractor from which
the model never starts answering. The local window helps only insofar as it
perturbs that tie in the right direction — which is why W=1024 fixed it twice
and then failed once: it is breaking a coin-flip, not enforcing a mechanism.

This reframes the quality gap: QSA matches dense wherever the continuation is
not sitting on a template near-tie (70K 8/8 with no window, repo-QA 3/3 at
100K), and loses when it is. The obvious follow-up is a **dense warm-up**: run
the first D decode steps with full attention (cost at 99K: D × ~88 ms; D=8 is
0.7 s, under 0.5 % of the 162 s prefill) so the answer branch is chosen
exactly, then switch to sparse. That is a mechanism-driven fix rather than a
window constant, and it is not yet implemented.

'''
s = s[:i] + add + s[i:]
p.write_text(s, encoding="utf-8")
print("mechanism recorded")
