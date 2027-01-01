"""Enable kv_rows (QSA sparse attention) on AMD in the flash-attention gate.

The mma-f16 kernel and the launch code already carry KV_rows; the selector only
allows it for NVIDIA Turing+. This widens the gate to AMD WMMA/MFMA so the
backend test can tell us whether the AMD instantiation is actually correct.
"""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "ggml" / "src" / "ggml-cuda" / "fattn.cu"
s = p.read_text(encoding="utf-8")

OLD = """        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }"""
NEW = """        const bool kv_rows_mma_ok =
            (GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) ||
            (GGML_CUDA_CC_IS_AMD(cc) && (amd_wmma_available(cc) || amd_mfma_available(cc)));
        if (!(kv_rows_mma_ok && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }"""

if "kv_rows_mma_ok" in s:
    print("already patched")
    raise SystemExit(0)
if OLD not in s:
    print("anchor missing")
    raise SystemExit(2)
p.write_text(s.replace(OLD, NEW, 1), encoding="utf-8")
print("patched", p)
