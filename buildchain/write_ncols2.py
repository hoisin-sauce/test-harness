from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

anchor = "### Clean-build validation (diagnostics stripped)"
i = s.index(anchor)
add = '''### 118K dispatch: narrowed to the `ncols2 > 1` gate (2026-12-12)

Widening the pick probe to 40 calls at 118,656 tokens shows **all 40 decode
calls pick TILE (200)** with the QSA mask shape (`mask 131072x1x1`,
`n_kv_max=2051`), yet `tile_shall_use_sparse` is still never called and no
sparse launch occurs. Since the picker and every input it sees are identical to
99K, the remaining difference is inside `launch_fattn_tile_switch_ncols1`'s
compile-time gate:

```cpp
if constexpr (!bias_indexed && !use_kv_rows &&
              ggml_cuda_flash_attn_ext_tile_may_use_sparse(DKQ, DV, ncols2, use_logit_softcap)) { ... }
```

`may_use_sparse` requires **`ncols2 > 1`**. If the tile-case selection yields
`ncols2 == 1` at 118K (e.g. because `gqa_opt_applies` flips at that shape), the
whole sparse branch is compiled out for that instantiation and never consulted —
which is exactly the observed behaviour (no `QSA_SHALL`, no launches, dense
speed, identical output).

The confirming probe — printing `ncols2` in
`launch_fattn_tile_switch_ncols1` at 99K vs 118K — did not land this turn (the
patch script hit a shell-quoting error), so this remains **the** next step, and
it is a one-line instrumentation plus, if confirmed, either a `may_use_sparse`
relaxation for `ncols2 == 1` or a fix to keep `ncols2 == gqa_ratio` at long
`n_kv`.

Still outstanding from the review: the 118K dense-vs-QSA run with 2+ reps, and
removal of `QSA_SPN` / `QSA_KERNEL_PICK` / `QSA_SHALL` before a final timing
build.

'''
s = s[:i] + add + s[i:]
p.write_text(s, encoding="utf-8")
print("ncols2 hypothesis recorded")
