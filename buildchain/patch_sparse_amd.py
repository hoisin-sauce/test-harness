"""Allow the tile sparse-attention path on all AMD (not just GCN/pre-RDNA).

tile_may_use_sparse already supports RDNA (it checks
ggml_cuda_fattn_tile_get_config_amd_rdna), but the runtime heuristic was gated
on GGML_CUDA_CC_IS_GCN, so RDNA always fell back to dense masked attention.
This is the mechanism Qwen4's QSA actually uses (mask + n_kv_max)."""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "ggml" / "src" / "ggml-cuda" / "fattn.cu"
s = p.read_text(encoding="utf-8")

OLD = "    if (GGML_CUDA_CC_IS_GCN(cc)) {"
NEW = ("    if (GGML_CUDA_CC_IS_AMD(cc)) { // QSA_RDNA: allow sparse on RDNA; "
       "tile_may_use_sparse already validates the RDNA config")
if "QSA_RDNA" in s:
    print("already patched")
    raise SystemExit(0)
if OLD not in s:
    print("anchor missing")
    raise SystemExit(2)
p.write_text(s.replace(OLD, NEW, 1), encoding="utf-8")
print("patched", p)
