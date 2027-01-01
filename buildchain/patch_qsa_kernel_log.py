"""Emit one-shot kernel-choice evidence for the QSA path.

Adds two stderr lines (once each per process):
  - quando tile_shall_use_sparse forces prefill dense on RDNA
  - when the tile launcher actually selects the sparse kernel
Comments are not present in binaries, so this uses real format strings which
can be verified with findstr on the built DLL.
"""
import sys
from pathlib import Path

src = Path(sys.argv[1])
cu = src / "ggml" / "src" / "ggml-cuda" / "fattn.cu"
tile = src / "ggml" / "src" / "ggml-cuda" / "fattn-tile.cuh"

if "QSA_KERNEL" in cu.read_text(encoding="utf-8"):
    print("already patched")
    raise SystemExit(0)

s = cu.read_text(encoding="utf-8")
A = """    if (GGML_CUDA_CC_IS_RDNA(cc) && Q->ne[1] != 1) {
        return false; // QSA_RDNA_DECODE_ONLY: 1 query/block, prefill must stay dense
    }"""
B = """    if (GGML_CUDA_CC_IS_RDNA(cc) && Q->ne[1] != 1) {
        static bool qsa_dense_logged = false;
        if (!qsa_dense_logged) {
            qsa_dense_logged = true;
            fprintf(stderr, "QSA_KERNEL: dense (rdna prefill ne1=%lld n_kv=%lld)\\n",
                    (long long) Q->ne[1], (long long) n_kv);
        }
        return false; // QSA_RDNA_DECODE_ONLY: 1 query/block, prefill must stay dense
    }"""
if A not in s:
    print("anchor cu missing")
    raise SystemExit(2)
cu.write_text(s.replace(A, B, 1), encoding="utf-8")

t = tile.read_text(encoding="utf-8")
A2 = """    if (ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, DKQ, DV)) {"""
B2 = """    if (ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, DKQ, DV)) {
        static bool qsa_sparse_logged = false;
        if (!qsa_sparse_logged) {
            qsa_sparse_logged = true;
            fprintf(stderr, "QSA_KERNEL: sparse tile dkq=%d dv=%d ne1=%lld n_kv=%lld n_kv_max=%d\\n",
                    DKQ, DV, (long long) dst->src[0]->ne[1], (long long) dst->src[1]->ne[1],
                    ggml_get_op_params_i32(dst, 4));
        }"""
if A2 not in t:
    print("anchor tile missing")
    raise SystemExit(3)
tile.write_text(t.replace(A2, B2, 1), encoding="utf-8")
print("instrumented kernel choice")
