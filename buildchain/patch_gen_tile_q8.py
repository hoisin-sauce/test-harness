"""Step 1 of the QSA enablement: emit q8_0 flash-attention tile instances.

The tile kernel already implements kv_rows, but only f16 K/V instances are
generated, so our production q8_0 KV cache has no tile kernel to run for
prefill. This adds q8_0-q8_0 to the tile generator (leaving the MMA list
untouched) and regenerates the instance files.
"""
import re
import subprocess
import sys
from pathlib import Path

src_root = Path(sys.argv[1])
gen = src_root / "ggml" / "src" / "ggml-cuda" / "template-instances" / "generate_cu_files.py"
s = gen.read_text(encoding="utf-8")

if "TYPES_KV_TILE_Q8" not in s:
    # define a separate list for tile, seeded with the existing types
    s = s.replace(
        'TYPES_KV_TILE_MMA = ["GGML_TYPE_F16"]',
        'TYPES_KV_TILE_MMA = ["GGML_TYPE_F16"]\n'
        'TYPES_KV_TILE_Q8  = ["GGML_TYPE_F16", "GGML_TYPE_Q8_0"]  # tile also runs q8_0 KV',
        1,
    )
    # the tile generation loop (first for-loop over TYPES_KV_TILE_MMA) uses the new list
    old_loop = ("for type_k in TYPES_KV_TILE_MMA:\n"
                "    for type_v in TYPES_KV_TILE_MMA:")
    new_loop = ("for type_k in TYPES_KV_TILE_Q8:\n"
                "    for type_v in TYPES_KV_TILE_Q8:")
    if old_loop not in s:
        print("tile loop anchor missing")
        raise SystemExit(2)
    s = s.replace(old_loop, new_loop, 1)
    gen.write_text(s, encoding="utf-8")
    print("generator patched")
else:
    print("generator already patched")

r = subprocess.run([sys.executable, str(gen)], cwd=str(gen.parent),
                   capture_output=True, text=True)
print("generator exit", r.returncode)
if r.returncode != 0:
    print(r.stdout[-800:])
    print(r.stderr[-800:])
    raise SystemExit(r.returncode)

inst = gen.parent
made = sorted(p.name for p in inst.glob("fattn-tile-instance-q8_0-q8_0-*.cu"))
print("q8_0 tile instances:", len(made))
for n in made:
    print("  ", n)
