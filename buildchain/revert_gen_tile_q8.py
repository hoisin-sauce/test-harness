"""Revert the q8_0 tile instances.

The tile kernel asserts at compile time that K/V are f16 (fattn-common.cuh:945
'bad type'), so q8_0 instances cannot exist. The QSA path therefore has to run
with f16 KV, where the f16-f16 tile instances already exist.
"""
import sys
from pathlib import Path

src_root = Path(sys.argv[1])
inst = src_root / "ggml" / "src" / "ggml-cuda" / "template-instances"
gen = inst / "generate_cu_files.py"

removed = 0
for p in inst.glob("fattn-tile-instance-q8_0-q8_0-*.cu"):
    p.unlink()
    removed += 1
print("removed q8 tile instances:", removed)

if gen.exists():
    s = gen.read_text(encoding="utf-8")
    s = s.replace("for type_k in TYPES_KV_TILE_Q8:\n    for type_v in TYPES_KV_TILE_Q8:",
                  "for type_k in TYPES_KV_TILE_MMA:\n    for type_v in TYPES_KV_TILE_MMA:", 1)
    gen.write_text(s, encoding="utf-8")
    print("generator reverted")
