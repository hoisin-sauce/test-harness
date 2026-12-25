"""Validate gpu_iq2_quantize.py (IQ2_XXS) with a dequant round-trip:
- error stats vs source (weighted NMSE)
- fixed-point check: quantize(dequant(quant(x))) should reproduce the same bytes
Usage: python tools/validate_iq2_gpu.py [--device cpu|cuda]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_iq2_quantize as q  # noqa: E402

SRC_H = ROOT / "buildchain" / "llama.cpp-basalt" / "ggml" / "src" / "ggml-common.h"


def extract_table(name: str):
    text = SRC_H.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"GGML_TABLE_BEGIN\([^,]+,\s*" + re.escape(name) + r",\s*\d+\)(.*?)GGML_TABLE_END", text, re.S)
    nums = re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(1))
    return [int(x, 0) for x in nums]


def dequant_xxs(blocks_u8: np.ndarray, ksigns: np.ndarray) -> np.ndarray:
    """blocks_u8 [R, nbl*66] -> float32 [R, nbl*256]."""
    R, nbytes = blocks_u8.shape
    nbl = nbytes // 66
    b = blocks_u8.reshape(R, nbl, 66)
    d = b[:, :, 0:2].copy().view("<f2").reshape(R, nbl).astype(np.float32)  # [R,nbl]
    q2 = b[:, :, 2:].copy().view("<u4").reshape(R, nbl, 16)           # [R,nbl,16]
    out = np.empty((R, nbl, 256), np.float32)
    # dequant grid: ggml-common.h iq2xxs_grid, uint64 bytes (pre-scaled fixed point)
    grid_bytes = np.array([[(int(GGRID[k]) >> (8 * j)) & 0xFF for j in range(8)] for k in range(256)],
                          dtype=np.int8)
    for ib in range(8):
        w0 = q2[:, :, 2 * ib]          # grid indices, 4 bytes (one per l)
        w1 = q2[:, :, 2 * ib + 1]      # signs (7 bits per l) + scale nibble (bits 28..31)
        db = d * (0.5 + (w1 >> 28)) * 0.25                          # [R,nbl]
        for l in range(4):
            gi = (w0 >> (8 * l)) & 0xFF
            sg = ksigns[(w1 >> (7 * l)) & 127]
            vals = grid_bytes[gi]                                    # [R,nbl,8]
            sign = np.where((sg[..., None] & (1 << np.arange(8))) != 0, -1.0, 1.0)
            out[:, :, ib * 32 + l * 8: ib * 32 + l * 8 + 8] = db[..., None] * vals * sign
    return out.reshape(R, nbl * 256)


GGRID = extract_table("iq2xxs_grid")


def main():
    dev = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--device" else "cpu"
    device = dev if (dev == "cpu" or torch.cuda.is_available()) else "cpu"
    print("device:", device)
    ksigns = np.array(extract_table("ksigns_iq2xs"), np.uint8)
    torch.manual_seed(0)
    R, N = 512, 2048
    x = (torch.randn(R, N, device=device) * 0.7).float()
    qw = (torch.rand(R, N, device=device) * 0.9 + 0.1).float()
    tables = q.load_tables(torch, device, "iq2_xxs")
    blocks = q.quantize_iq2_xxs(torch, x, qw, tables, device, chunk_rows=256)
    bnp = blocks.cpu().numpy()
    y = dequant_xxs(bnp, ksigns)
    xnp = x.cpu().numpy()
    wnp = qw.cpu().numpy()
    nmse = float(((y - xnp) ** 2).sum() / (xnp ** 2).sum())
    wnmse = float((wnp * (y - xnp) ** 2).sum() / (wnp * xnp ** 2).sum())
    maxerr = float(np.abs(y - xnp).max())
    print(f"roundtrip: NMSE {nmse:.4f} weighted NMSE {wnmse:.4f} max|err| {maxerr:.3f}")
    # fixed-point: quantize the dequantized values again
    yt = torch.from_numpy(y).to(device)
    blocks2 = q.quantize_iq2_xxs(torch, yt, qw, tables, device, chunk_rows=256)
    b2 = blocks2.cpu().numpy()
    same_bytes = float((b2 == bnp).mean())
    same_blocks = float((b2.reshape(R, -1, 66) == bnp.reshape(R, -1, 66)).all(axis=2).mean())
    print(f"fixed-point: identical bytes {same_bytes * 100:.2f}% identical blocks {same_blocks * 100:.2f}%")
    ok = nmse < 0.35 and same_bytes > 0.5
    print("VALIDATION", "OK" if ok else "CHECK")


if __name__ == "__main__":
    main()
