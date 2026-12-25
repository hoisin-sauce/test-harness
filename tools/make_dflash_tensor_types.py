"""Emit a llama-quantize --tensor-type-file for the DFlash2 drafter.

Block weights (blk.*.weight, fc.weight, selector_hidden.weight) -> q4_K.
Selector tables stay q8_0; F32 norms/conv bases stay f32.

Usage: python tools/make_dflash_tensor_types.py SRC.gguf OUT.txt
"""
import sys
import gguf
from pathlib import Path

SRC, DST = sys.argv[1], sys.argv[2]

r = gguf.GGUFReader(SRC)
lines = []
for t in r.tensors:
    name = t.name
    cur = int(t.tensor_type)
    if cur == 0:  # F32 (norms, conv bases, small f32 weights)
        typ = "f32"
    elif name in ("selector_predecessor.weight", "selector_successor.weight"):
        typ = "q8_0"
    elif ".weight" in name:
        typ = "q4_K"
    else:
        typ = None
    if typ is None:
        raise SystemExit(f"unmapped tensor {name} type {cur}")
    lines.append(f"{name}={typ}")
Path(DST).write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {len(lines)} rules -> {DST}")
for s in lines[:8]:
    print(" ", s)
