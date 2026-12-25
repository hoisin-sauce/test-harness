"""Compare decoded STQ weights against the baseline UD-IQ2_XXS weights.

For a few routed experts: dequantize the STQ-decoded intermediate (Q8_0 bytes
from qwen4-35b-stq-fp16.gguf) and the baseline gate experts (from the template
GGUF shards, using the tensor type's own dequant) and report cosine / rel RMS.
"""
from __future__ import annotations

import sys
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_iq2_gpu as V  # noqa: E402

BENCH = ROOT / "buildchain" / "stq_bench"
TPL_DIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"


class T:
    def __init__(self, path: Path):
        self.path = path
        self.r = gguf.GGUFReader(str(path))
        self.map = {t.name: t for t in self.r.tensors}
        self.f = open(path, "rb")

    def read(self, name: str, byte_off: int, nbytes: int) -> bytes:
        t = self.map[name]
        self.f.seek(int(t.data_offset) + byte_off)
        return self.f.read(nbytes)


def dequant_q8_0(raw: bytes, n: int) -> np.ndarray:
    b = np.frombuffer(raw, np.uint8).reshape(-1, 34)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1)
    q = b[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * d[:, None]).reshape(-1)[:n]


def dequant_iq2_xs(raw: bytes, n: int, ksigns: np.ndarray) -> np.ndarray:
    """block_iq2_xs: fp16 d (2) + qs[32] u16 (64) + scales[8] u8 = 74 bytes."""
    GXS = V.extract_table("iq2xs_grid")
    grid_bytes = np.array([[(int(GXS[k]) >> (8 * j)) & 0xFF for j in range(8)] for k in range(512)],
                          dtype=np.int8)
    b = np.frombuffer(raw, np.uint8).reshape(-1, 74)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1)
    qs = b[:, 2:66].copy().view("<u2").reshape(-1, 32)
    sc = b[:, 66:74].copy()
    out = np.empty((b.shape[0], 256), np.float32)
    for ib32 in range(8):
        db = [d * (0.5 + (sc[:, ib32] & 0xF)) * 0.25,
              d * (0.5 + (sc[:, ib32] >> 4)) * 0.25]
        for l in range(4):
            w0 = qs[:, 4 * ib32 + l]
            gi = (w0 & 511).astype(np.int64)
            sg = ksigns[(w0 >> 9) & 127]
            vals = grid_bytes[gi]
            sign = np.where((sg[:, None] & (1 << np.arange(8))) != 0, -1.0, 1.0)
            out[:, ib32 * 32 + l * 8: ib32 * 32 + l * 8 + 8] = db[l // 2][:, None] * vals * sign
    return out.reshape(-1)[:n]


def main():
    ks = np.array(V.extract_table("ksigns_iq2xs"), np.uint8)
    stq = T(BENCH / "qwen4-35b-stq-fp16.gguf")
    tpls = [T(p) for p in sorted(TPL_DIR.glob("*.gguf"))]
    tpl = {n: (i, t) for i, T_ in enumerate(tpls) for n, t in T_.map.items()}
    print("types:", {n: int(t.tensor_type) for i, T_ in enumerate(tpls) for n, t in T_.map.items()
                     if n.endswith('ffn_gate_exps.weight') and n.startswith('blk.0.')})
    out = []
    for layer, e in ((0, 0), (0, 137), (5, 7), (20, 100), (33, 255)):
        name = f"blk.{layer}.ffn_gate_exps.weight"
        # STQ intermediate Q8_0
        ts = stq.map[name]
        ne = [int(x) for x in ts.shape]
        rows_per_expert = ne[1]  # 512
        n_per_expert_q8 = ne[0] * rows_per_expert // 32 * 34
        raw_stq = stq.read(name, e * n_per_expert_q8, n_per_expert_q8)
        w_stq = dequant_q8_0(raw_stq, ne[0] * rows_per_expert).reshape(rows_per_expert, ne[0])

        # baseline
        si, tt = tpl[name]
        ttype = int(tt.tensor_type)
        n_per_expert = int(tt.n_bytes) // ne[2]
        raw_tpl = tpls[si].read(name, e * n_per_expert, n_per_expert)
        if ttype == 16:
            w_tpl = V.dequant_xxs(np.frombuffer(raw_tpl, np.uint8).reshape(1, n_per_expert), ks)[0]
        elif ttype == 17:
            w_tpl = dequant_iq2_xs(raw_tpl, ne[0] * rows_per_expert, ks)
        else:
            print(f"L{layer} e{e}: template type {ttype} not handled; skipping"); continue
        w_tpl = w_tpl.reshape(rows_per_expert, ne[0])

        cos = float((w_stq * w_tpl).sum() / (np.linalg.norm(w_stq) * np.linalg.norm(w_tpl)))
        rel = float(np.sqrt(((w_stq - w_tpl) ** 2).mean()) / np.sqrt((w_stq ** 2).mean()))
        rms_s, rms_b = float(np.sqrt((w_stq ** 2).mean())), float(np.sqrt((w_tpl ** 2).mean()))
        out.append((cos, rel))
        print(f"L{layer:02d} e{e:3d} (base type {ttype}): cos {cos:.4f} relRMSdiff {rel:.4f} "
              f"rms STQ {rms_s:.4f} rms base {rms_b:.4f}")
    print("mean cos", round(float(np.mean([o[0] for o in out])), 4),
          "mean relRMSdiff", round(float(np.mean([o[1] for o in out])), 4))


if __name__ == "__main__":
    main()
