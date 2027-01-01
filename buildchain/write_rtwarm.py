from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

anchor = "### Clean-build validation (diagnostics stripped)"
i = s.index(anchor)
add = '''### Runtime warm-up via the mask input: quality yes, speed no (2026-12-12)

Attempted to keep graphs reusable by moving the warm-up out of the op params and
into the per-ubatch **mask**: build the QSA layer with a large local-window
capacity (`QSA_LOCAL=8192`, so `n_sel = 10,243`), and have the host fill the
window with real cells only while `pos - prompt_end < QSA_WARMUP_D`, `-1` after
(the mask op ignores negative cells, so normal steps keep 2,048 visible cells).

| setting | recall | decode |
|---|---|---|
| QSA + W=8192 cap, warm-up 6, **reuse ON** | **6/6 ×3** | **12.45 / 12.70 / 12.69 tok/s** |

Quality is fixed, speed is not — the run is dense-speed again. The reason is one
level lower than the earlier diagnosis: `llm_graph_input_kpool::can_reuse()`
returns true when the ubatch shape matches, so `set_input()` is **not called
again** and the mask input keeps its warm-up contents. Refreshing inputs
requires `can_reuse()` to return false, which rebuilds the graph — i.e. the same
cost as `LLAMA_GRAPH_REUSE_DISABLE=1`.

So on this build the two mechanisms are coupled: per-token decisions cost the
graph rebuild, and the rebuild costs ~13 % of decode throughput. The best
quality+speed point remains:

| configuration | recall | decode | vs dense |
|---|---|---|---|
| bare sparse (`QSA_LOCAL=0`) | 0/6 ×3 | 49.5–49.7 | 4.4× |
| **sparse + warm-up 6/8, reuse disabled** | **6/6** | **43.0–44.1** | **3.8×** |
| warm-up via mask input, reuse on | 6/6 | 12.5 | 1.1× (frozen) |

Recovering the last 13 % needs input refresh without graph rebuild — a framework
change (e.g. re-uploading designated inputs independently of graph reuse), not
an env switch. Recorded as the remaining gap to the ≥46 tok/s target.

'''
s = s[:i] + add + s[i:]
p.write_text(s, encoding="utf-8")
print("runtime warm-up attempt recorded")
