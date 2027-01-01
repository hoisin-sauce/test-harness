from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

anchor = "### Clean-build validation (diagnostics stripped)"
i = s.index(anchor)
add = '''### 118K: the tile switch is never reached (2026-12-12)

Instrumented both ends of the attention dispatch at 98,848 and 118,656 tokens
(same settings: `QSA_LOCAL=0`, `QSA_WARMUP_D=6`, decode calls only):

| probe | 98,848 | 118,656 |
|---|---|---|
| `ggml_cuda_get_best_fattn_kernel` return | **TILE (200)** | **TILE (200)** |
| its inputs (`n_kv`, `n_kv_max`, mask) | 131072, 2051, 131072×1×1 | 131072, 2051, 131072×1×1 |
| `tile_shall_use_sparse` called | yes | **no — not once** |
| sparse tile launches | yes | **0** |

So the picker agrees at both lengths and the shapes are identical; the sparse
decision is never consulted because the attention op at 118,656 tokens does not
reach `launch_fattn_tile_switch_ncols1` at all. The length-dependent difference
is therefore **above** the sparse logic, in the `ggml_cuda_flash_attn_ext`
dispatch (an early branch, or a different op variant being chosen for that
shape), not in `shall_use_sparse` and not in the DKQ table.

Next step is narrow: instrument the entry of `ggml_cuda_flash_attn_ext` (which
branch it takes and why) at 99K vs 118K, since everything below it is already
proven identical.

Temporary instrumentation currently in the tree: `QSA_SPN` (sparse launches),
`QSA_KERNEL_PICK` (picker result), `QSA_SHALL` (sparse decision inputs). They
print a handful of lines once and must be removed before a final timing build.

'''
s = s[:i] + add + s[i:]
p.write_text(s, encoding="utf-8")
print("118K dispatch finding recorded")
