"""Hot-path kernel experiment: the tile the experts actually use.

Trace shows IQ2_XXS is dispatched at J=8/16 (ub 256), never J=128. So retune
the J=16 non-fallback entry (line 174) instead:

    CASE(IQ2_XXS, 128, 2, 64, 16, ...)   ->   CASE(IQ2_XXS, 128, 4, 64, 16, ...)

occupancy 2 -> 4 only: launch_bounds/register budget, no change to the math,
so a correctness risk is not expected. Hypothesis: the small expert tile is
latency-bound, more resident blocks per CU hides it.
"""
import shutil
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "ggml" / "src" / "ggml-cuda" / "mmq-config-rdna4.cuh"
bak = p.with_suffix(".cuh.bak2")
if not bak.exists():
    shutil.copy2(p, bak)

OLD = "    CASE(GGML_TYPE_IQ2_XXS, 128, 2,  64,  16, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, false, false);"
NEW = "    CASE(GGML_TYPE_IQ2_XXS, 128, 4,  64,  16, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, false, false); // HOT_OCC4"

s = p.read_text(encoding="utf-8")
if "HOT_OCC4" in s:
    print("already patched")
    raise SystemExit(0)
if s.count(OLD) != 1:
    print("anchor count", s.count(OLD))
    raise SystemExit(2)
p.write_text(s.replace(OLD, NEW, 1), encoding="utf-8")
print("patched occupancy 2 -> 4 for IQ2_XXS J=16 (fb=0)")
