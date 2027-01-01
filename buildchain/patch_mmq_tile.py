"""Kernel-level experiment: retune the IQ2_XXS J=128 MMQ tile for gfx1200.

Current non-fallback entry (used for our batch sizes):
    CASE(IQ2_XXS, nthreads=256, occ=2, I=128, J=128, ...)

Variant: 128 threads and 64 rows per tile (I=64), doubling the number of
concurrently resident blocks. On wave32 RDNA that can improve latency hiding;
alternatively it can lose throughput to more K-loop iterations. The point is
to test a kernel parameter, not a server flag.
"""
import shutil
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "ggml" / "src" / "ggml-cuda" / "mmq-config-rdna4.cuh"
bak = p.with_suffix(".cuh.bak")
if not bak.exists():
    shutil.copy2(p, bak)

OLD = "    CASE(GGML_TYPE_IQ2_XXS, 256, 2, 128, 128, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, false, false);"
NEW = "    CASE(GGML_TYPE_IQ2_XXS, 128, 2,  64, 128, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, false, false); // TILE_RETUNE"

s = p.read_text(encoding="utf-8")
if "TILE_RETUNE" in s:
    print("already patched")
    raise SystemExit(0)
if OLD not in s:
    print("anchor missing")
    raise SystemExit(2)
p.write_text(s.replace(OLD, NEW, 1), encoding="utf-8")
print("patched:", p)
print("old:", OLD.strip())
print("new:", NEW.strip())
