"""RDNA sparse attention is single-query per block (ncols1 == 1), so using it
for *prefill* is pathologically slow: 57K prompt tokens become 57K sequential
blocks. Restrict the sparse path to decode (Q->ne[1] == 1) on RDNA; prefill
stays dense (the mask still encodes the selection, so results are unchanged).
"""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "ggml" / "src" / "ggml-cuda" / "fattn.cu"
s = p.read_text(encoding="utf-8")

if "QSA_RDNA_DECODE_ONLY" in s:
    print("already patched")
    raise SystemExit(0)

ANCHOR = """    if (GGML_CUDA_CC_IS_AMD(cc)) { // QSA_RDNA: allow sparse on RDNA; tile_may_use_sparse already validates the RDNA config"""
GUARD = """    if (GGML_CUDA_CC_IS_RDNA(cc) && Q->ne[1] != 1) {
        return false; // QSA_RDNA_DECODE_ONLY: 1 query/block, prefill must stay dense
    }

""" + ANCHOR

if ANCHOR not in s:
    print("anchor missing")
    raise SystemExit(2)
p.write_text(s.replace(ANCHOR, GUARD, 1), encoding="utf-8")
print("patched")
