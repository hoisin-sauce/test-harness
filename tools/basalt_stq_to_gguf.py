#!/usr/bin/env python3
"""Convert a Qwen4-35B-A3B STQ-Trellis (PAIR1, experts.layout v8) .basalt pack to llama.cpp GGUF.

Phase 2 of the Basalt-on-AMD investigation (kernel/basalt-aggregate-decode).

Reads the STQ trellis-coded routed experts out of a .basalt pack with the MIT
reference decoder (buildchain/basalt-reference, tools/convert/stq.py —
Hadamard-128 rotated, 16x16 tail-biting trellis tiles, PAIR1 codebook, mixed
per-expert bitrate), decodes them to fp32 and writes a single-file GGUF whose

- non-expert tensors are copied bit-identically from a template GGUF (the
  UD-IQ2_XXS the fork already serves), and
- routed-expert tensors (blk.N.ffn_{gate,up,down}_exps) hold the decoded STQ
  weights as fp16.

Run llama-quantize on the output for the serving quant. The writer streams:
the full tensor layout (sizes are fixed by geometry) is computed up front, so
the header is written first and one layer's decoded experts sit in memory at
a time (the fp16 GGUF is ~65 GB).

Blob layout, verified against the engine (basalt-reference
include/basalt/kernels/cpu/exl3_cpu.cpp + expert_layout.hpp, writer
tools/convert/stq_pack.py read_expert_blob):

    [ gate trellis | up trellis | down trellis
      suh_g fp16[k=ne] | svh_g fp16[m=nf] | suh_u fp16[ne] | svh_u fp16[nf]
      suh_d fp16[nf] | svh_d fp16[ne] ]

Trellis tiles are pair-major [OT/2][IT][2][n] uint16 (OT = m/16 outputs,
IT = k/16 inputs); W = diag(suh) . H128 . inner . H128 . diag(svh), y = xW.
experts.layout v8: layer line `l gu_type d_type offset max_blob up_type`,
expert lines `e layer expert gu_type d_type up_type blob_bytes`; a layer's
experts sit at the running sum of blob sizes from the layer offset, in expert
order.

Usage:
  python tools/basalt_stq_to_gguf.py --pack PATH.basalt --template GGUF --out OUT.gguf
      [--workers N] [--layers 0,1,2] [--check-expert layer:expert ...]

Self-tests (no pack needed):
  python tools/basalt_stq_to_gguf.py --self-test
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent          # whack-arch
BASALT_TOOLS = ROOT / "buildchain" / "basalt-reference" / "tools"
for p in (str(BASALT_TOOLS), str(BASALT_TOOLS / "convert")):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_file import ModelFile  # noqa: E402
import stq  # noqa: E402
import exl3  # noqa: E402
import gguf  # noqa: E402
from gguf import GGUFValueType as VT  # noqa: E402
from gguf import GGMLQuantizationType as QType  # noqa: E402

TEMPLATE_ROOT = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
DEFAULT_TEMPLATE = TEMPLATE_ROOT / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"

EXPERT_SUFFIXES = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
_LAYER_RE = re.compile(r"^blk\.(\d+)\.")

# ggml type ids for STQ PAIR1 rates (stq_pack.pair1_type_id)
PAIR1_TYPE_BASE = 192      # n = 24..64
PAIR1_EXT_TYPE_BASE = 213  # n = 16..22


def n_from_type(tid: int) -> int:
    if PAIR1_TYPE_BASE <= tid <= PAIR1_TYPE_BASE + 20:
        return 24 + 2 * (tid - PAIR1_TYPE_BASE)
    if PAIR1_EXT_TYPE_BASE <= tid <= PAIR1_EXT_TYPE_BASE + 3:
        return 16 + 2 * (tid - PAIR1_EXT_TYPE_BASE)
    raise ValueError(f"type id {tid} is not an STQ PAIR1 rate")


# ---------------------------------------------------------------- layout ----

def parse_experts_layout(text: str) -> dict[int, dict]:
    """v8 experts.layout -> {layer: {'offset','gu','d','up','max_blob','total',
    'experts': {e: {'gu','d','up','bytes','off'}}}}."""
    layers: dict[int, dict] = {}
    header_ok = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            if line.startswith("# experts v"):
                ver = line.split("experts v", 1)[1].split(":", 1)[0].split()[0]
                if ver not in ("7", "8"):
                    raise ValueError(f"experts.layout version {ver} not supported (want 7/8)")
                header_ok = True
            continue
        parts = line.split()
        if parts[0] == "e":
            if len(parts) < 7:
                raise ValueError(f"bad expert line {line!r}")
            lay, e, gu, d, up, blob = (int(x) for x in parts[1:7])
            layers[lay]["experts"][e] = {"gu": gu, "d": d, "up": up, "bytes": blob}
        else:
            lay = int(parts[0])
            info = layers.setdefault(lay, {"experts": {}})
            info["gu"], info["d"], info["offset"] = int(parts[1]), int(parts[2]), int(parts[3])
            if len(parts) >= 5:
                info["max_blob"] = int(parts[4])
            if len(parts) >= 6:
                info["up"] = int(parts[5])
    if not header_ok:
        raise ValueError("experts.layout: missing '# experts vN' header")
    for lay, info in layers.items():
        off = info["offset"]
        for e in sorted(info["experts"]):
            rec = info["experts"][e]
            rec["off"] = off
            off += rec["bytes"]
        info["total"] = off - info["offset"]
    return layers


class ExpertSectionReader:
    """Random access to expert blobs inside the experts section (possibly a pack part).

    Thread-safe: the worker pool shares one instance, so every seek+read is
    serialized (decode compute dominates; the serialized reads cost little).
    """

    def __init__(self, mf: ModelFile):
        import threading
        self.path, self.section_off, self.section_size = mf.at("experts")
        self._fh: "open | None" = None
        self._lock = threading.Lock()

    def read(self, blob_off: int, blob_bytes: int) -> bytes:
        if self._fh is None:
            self._fh = open(self.path, "rb")
        with self._lock:
            self._fh.seek(self.section_off + blob_off)
            data = self._fh.read(blob_bytes)
        if len(data) != blob_bytes:
            raise IOError(f"experts section: short read at +{blob_off} ({len(data)} of {blob_bytes})")
        return data

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


# ---------------------------------------------------------------- decode ----

_HAD: "np.ndarray | None" = None


def _had() -> np.ndarray:
    global _HAD
    if _HAD is None:
        _HAD = exl3.hadamard().astype(np.float32)
    return _HAD


def decode_matrix(pm: np.ndarray, suh: np.ndarray, svh: np.ndarray, k: int, m: int, n: int) -> np.ndarray:
    """One STQ PAIR1 matrix -> fp32 W [k, m] from pair-major tiles [OT/2, IT, 2, n]."""
    ot, it = m // 16, k // 16
    if pm.shape != (ot // 2, it, 2, n):
        raise ValueError(f"pair-major tiles {pm.shape} != ({ot // 2}, {it}, 2, {n})")
    pack = pm.transpose(1, 0, 2, 3).reshape(it, ot, n)
    inner = stq.tile_weights(pack.reshape(-1, n), n).view("<f2").astype(np.float32)
    inner = inner.reshape(it, ot, 16, 16).transpose(0, 2, 1, 3).reshape(k, m)
    h = _had()
    w = (h @ inner.reshape(k // 128, 128, m)).reshape(k, m)
    w *= suh.astype(np.float32)[:, None]
    w = (w.reshape(k, m // 128, 128) @ h).reshape(k, m)
    w *= svh.astype(np.float32)[None, :]
    return w


def split_blob(blob: bytes, n_embd: int, n_ff: int, ng: int, nu: int, nd: int):
    """Blob -> (gu_pm, up_pm, d_pm, suh_g, svh_g, suh_u, svh_u, suh_d, svh_d).

    The gate and up matrices may carry different rates (the v8 line has a
    separate up_type), so each trellis is sized by its own rate."""
    gu_bytes = (n_embd * n_ff * ng) // 128
    up_bytes = (n_embd * n_ff * nu) // 128
    d_bytes = (n_ff * n_embd * nd) // 128
    off = 0
    gu_pm = np.frombuffer(blob[off:off + gu_bytes], "<u2").reshape(n_ff // 32, n_embd // 16, 2, ng)
    off += gu_bytes
    up_pm = np.frombuffer(blob[off:off + up_bytes], "<u2").reshape(n_ff // 32, n_embd // 16, 2, nu)
    off += up_bytes
    d_pm = np.frombuffer(blob[off:off + d_bytes], "<u2").reshape(n_embd // 32, n_ff // 16, 2, nd)
    off += d_bytes
    tail = np.frombuffer(blob[off:], "<f2")
    want_tail = 3 * (n_embd + n_ff)
    if tail.size != want_tail:
        raise ValueError(f"scale tail {tail.size} f16 != {want_tail} (rates {ng}/{nu}/{nd} wrong?)")
    p = 0
    suh_g = tail[p:p + n_embd]; p += n_embd
    svh_g = tail[p:p + n_ff]; p += n_ff
    suh_u = tail[p:p + n_embd]; p += n_embd
    svh_u = tail[p:p + n_ff]; p += n_ff
    suh_d = tail[p:p + n_ff]; p += n_ff
    svh_d = tail[p:p + n_embd]
    return gu_pm, up_pm, d_pm, suh_g, svh_g, suh_u, svh_u, suh_d, svh_d


def expected_blob_bytes(n_embd: int, n_ff: int, ng: int, nu: int, nd: int) -> int:
    return (n_embd * n_ff * (ng + nu + nd)) // 128 + 2 * 3 * (n_embd + n_ff)


def decode_blob(blob: bytes, n_embd: int, n_ff: int, ng: int, nu: int, nd: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An expert blob -> (gate W [ne, nf], up W [ne, nf], down W [nf, ne]) fp32."""
    gu_pm, up_pm, d_pm, suh_g, svh_g, suh_u, svh_u, suh_d, svh_d = split_blob(blob, n_embd, n_ff, ng, nu, nd)
    w_g = decode_matrix(gu_pm, suh_g, svh_g, n_embd, n_ff, ng)
    w_u = decode_matrix(up_pm, suh_u, svh_u, n_embd, n_ff, nu)
    w_d = decode_matrix(d_pm, suh_d, svh_d, n_ff, n_embd, nd)
    return w_g, w_u, w_d


def reference_decode_blob(blob: bytes, n_embd: int, n_ff: int, ng: int, nu: int, nd: int):
    """stq.py's float64 reference for the same blob (validation oracle)."""
    gu_pm, up_pm, d_pm, suh_g, svh_g, suh_u, svh_u, suh_d, svh_d = split_blob(blob, n_embd, n_ff, ng, nu, nd)

    def pack_of(pm, k, m, n):
        ot, it = m // 16, k // 16
        return pm.transpose(1, 0, 2, 3).reshape(it, ot, n)

    w_g = stq.weight(pack_of(gu_pm, n_embd, n_ff, ng), suh_g, svh_g, ng)
    w_u = stq.weight(pack_of(up_pm, n_embd, n_ff, nu), suh_u, svh_u, nu)
    w_d = stq.weight(pack_of(d_pm, n_ff, n_embd, nd), suh_d, svh_d, nd)
    return w_g, w_u, w_d


def check_expert(blob: bytes, n_embd: int, n_ff: int, ng: int, nu: int, nd: int) -> dict:
    """NMSE / max-abs / cosine of our fp32 decode against the float64 reference."""
    ref = reference_decode_blob(blob, n_embd, n_ff, ng, nu, nd)
    ours = decode_blob(blob, n_embd, n_ff, ng, nu, nd)
    out = {}
    for name, a, b in zip(("gate", "up", "down"), ours, ref):
        denom = float(np.mean(np.asarray(b, np.float64) ** 2)) or 1.0
        out[name] = {"nmse": float(np.mean((a - b) ** 2)) / denom,
                     "max_abs": float(np.max(np.abs(a - b))),
                     "cosine": float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))}
    return out


def decode_layer_experts(reader: ExpertSectionReader, lay_info: dict,
                         n_embd: int, n_ff: int, n_expert: int, workers: int,
                         dtype: np.dtype = np.float16):
    """One layer's experts -> three arrays in GGUF memory order:
    gate/up [n_expert, n_ff, n_embd] and down [n_expert, n_embd, n_ff].
    dtype: np.float16 (2 bytes/weight) or the Q8_0-encoded uint8 plan
    (~1.06 bytes/weight, ggml block_q8_0: fp16 scale per 32 values)."""
    dtype_ok = dtype in (np.float16, np.uint8)

    def work(e: int):
        rec = lay_info["experts"][e]
        ng, nu, nd = n_from_type(rec["gu"]), n_from_type(rec["up"]), n_from_type(rec["d"])
        if rec["bytes"] != expected_blob_bytes(n_embd, n_ff, ng, nu, nd):
            raise ValueError(f"expert {e}: {rec['bytes']} bytes != expected "
                             f"{expected_blob_bytes(n_embd, n_ff, ng, nu, nd)} (rates {ng}/{nu}/{nd})")
        blob = reader.read(rec["off"], rec["bytes"])
        w_g, w_u, w_d = decode_blob(blob, n_embd, n_ff, ng, nu, nd)
        if not (np.isfinite(w_g).all() and np.isfinite(w_u).all() and np.isfinite(w_d).all()):
            raise ValueError(f"expert {e} (layer blob at +{rec['off']}): non-finite decode — aborting")
        return e, (w_g, w_u, w_d)

    def decode_all(worker_count: int):
        if dtype == np.uint8:
            row_bytes = n_ff * n_embd // 32 * 34
            g = np.empty((n_expert, row_bytes), np.uint8)
            u = np.empty((n_expert, row_bytes), np.uint8)
            d = np.empty((n_expert, n_embd * n_ff // 32 * 34), np.uint8)
        else:
            g = np.empty((n_expert, n_ff, n_embd), dtype)
            u = np.empty((n_expert, n_ff, n_embd), dtype)
            d = np.empty((n_expert, n_embd, n_ff), dtype)
        with ThreadPoolExecutor(max_workers=worker_count) as ex:
            for e, (w_g, w_u, w_d) in ex.map(work, range(n_expert)):
                g[e] = quantize_plan(w_g.T, dtype)
                u[e] = quantize_plan(w_u.T, dtype)
                d[e] = quantize_plan(w_d.T, dtype)
        return g, u, d

    try:
        return decode_all(workers)
    except (MemoryError, OSError) as exc:
        # transient system-commit pressure (other processes loading models):
        # retry once with half the workers, serially if needed
        print(f"decode hit {type(exc).__name__}; retrying with fewer workers", flush=True)
        try:
            return decode_all(max(2, workers // 2))
        except (MemoryError, OSError):
            print("retry failed; decoding serially", flush=True)
            return decode_all(1)


def quantize_plan(w: np.ndarray, dtype: np.dtype):
    """A decoded fp32 matrix -> the bytes to embed in a GGUF tensor."""
    if dtype == np.float16:
        return w.astype(np.float16)
    if dtype == np.uint8:
        return quantize_q8_0(w)
    raise ValueError(f"unsupported expert dtype {dtype}")


def quantize_q8_0(w: np.ndarray) -> np.ndarray:
    """ggml Q8_0: blocks of 32, fp16 scale d = amax/127, int8 round(x/d).

    Matches quantize_row_q8_0_ref (ggml/quants.c): d is stored as fp16, so
    the quantized values use the fp16-rounded scale to stay consistent with
    llama.cpp's dequantization.
    """
    w = np.ascontiguousarray(w, dtype=np.float32)
    flat = w.reshape(-1)
    n = flat.size
    if n % 32:
        raise ValueError(f"q8_0 needs a multiple of 32 values, got {n}")
    blocks = flat.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d32 = amax / np.float32(127.0)
    zero = d32 == 0
    d32 = np.where(zero, np.float32(1.0), d32)          # avoid div-by-0; qs all 0 anyway
    d16 = d32.astype(np.float16).astype(np.float32)      # the scale the reader sees
    q = np.rint(blocks / d16[:, None]).astype(np.int8)
    q = np.clip(q, -127, 127)
    q[zero] = 0
    out = np.empty((blocks.shape[0], 34), np.uint8)
    out[:, 0:2] = d16.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.reshape(-1)


# ------------------------------------------------------------ gguf writer ----

_GGUF_MAGIC = b"GGUF"
_VALUE_FMT = {
    VT.UINT8: "<B", VT.INT8: "<b", VT.UINT16: "<H", VT.INT16: "<h",
    VT.UINT32: "<I", VT.INT32: "<i", VT.FLOAT32: "<f",
    VT.BOOL: "<B", VT.UINT64: "<Q", VT.INT64: "<q", VT.FLOAT64: "<d",
}


def gguf_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def copy_field_raw(field) -> bytes:
    """A GGUFReader field -> the raw KV value bytes it occupies in a v3 file."""
    main = field.types[0]
    if main == VT.ARRAY:
        sub = field.types[-1]
        out = bytearray(struct.pack("<I", int(sub)) + struct.pack("<Q", len(field.data)))
        if sub == VT.STRING:
            for i in field.data:
                out += gguf_string(str(field.parts[i].tobytes(), "utf-8"))
        else:
            for i in field.data:
                out += field.parts[i].tobytes()
        return bytes(out)
    if main == VT.STRING:
        return gguf_string(str(field.parts[field.data[0]].tobytes(), "utf-8"))
    return field.parts[field.data[0]].tobytes()


class GGUFWriterStream:
    """Single-pass streaming GGUF v3 writer with an up-front tensor plan."""

    def __init__(self, path: Path, kvs: list[bytes], tensors: list[dict], alignment: int = 32):
        """tensors: [{name, ne (GGUF order), dtype (ggml id int), nbytes}] in file order."""
        self.path = Path(path)
        self.alignment = alignment
        off = 0
        for t in tensors:
            pad = (-off) % alignment
            off += pad
            t["off"] = off
            off += t["nbytes"]
        self.total_data = off
        header = bytearray()
        header += _GGUF_MAGIC
        header += struct.pack("<I", 3)
        header += struct.pack("<Q", len(tensors))
        header += struct.pack("<Q", len(kvs))
        for kv in kvs:
            header += kv
        for t in tensors:
            header += gguf_string(t["name"])
            header += struct.pack("<I", len(t["ne"]))
            header += b"".join(struct.pack("<Q", int(n)) for n in t["ne"])
            header += struct.pack("<I", int(t["dtype"]))
            header += struct.pack("<Q", t["off"])
        self._fh = open(self.path, "wb")
        # GGUF: the data section starts at the header end ALIGNED UP to the
        # alignment, and tensor offsets are relative to that. Pad the header
        # first, then place tensors at base + off.
        base = (len(header) + alignment - 1) // alignment * alignment
        self._fh.write(bytes(header))
        self._fh.write(b"\0" * (base - len(header)))
        self.header_end = base
        self._pos = base
        # tensor offsets are relative to the aligned data section start
        self._expect = [(base + t["off"], t["nbytes"], t["name"]) for t in tensors]
        self._ti = 0
        if self._expect and self._expect[0][0] > self._pos:
            pad = self._expect[0][0] - self._pos
            self._fh.write(b"\0" * pad)
            self._pos += pad
        elif self._expect and self._expect[0][0] < self._pos:
            raise IOError(f"header overrun: {self._pos} > first tensor offset {self._expect[0][0]}")

    def write_tensor_data(self, data: bytes) -> None:
        off, nbytes, name = self._expect[self._ti]
        if len(data) != nbytes:
            raise IOError(f"{name}: tensor data {len(data)} != planned {nbytes}")
        if self._pos != off:
            raise IOError(f"{name}: stream at +{self._pos}, planned tensor at +{off}")
        self._fh.write(data)
        self._pos += len(data)
        self._ti += 1
        if self._ti < len(self._expect):
            nxt = self._expect[self._ti][0]
            if nxt > self._pos:
                pad = nxt - self._pos
                self._fh.write(b"\0" * pad)
                self._pos += pad

    def finish(self) -> None:
        if self._ti != len(self._expect):
            raise IOError(f"unfinished: wrote {self._ti} of {len(self._expect)} tensors")
        self._fh.flush()
        self._fh.close()


# ------------------------------------------------------------ template ------

_LAYER_OF_NAME = None


def layer_of(name: str) -> int:
    m = _LAYER_RE.match(name)
    if not m:
        raise ValueError(f"{name}: no layer number")
    return int(m.group(1))


def template_plan(paths: list[Path]) -> tuple[list[dict], dict[str, tuple[int, int]]]:
    """Tensor plan from the template shards: every tensor in template order, expert
    ones re-planned as fp16; plus {tensor_name: (shard_idx, data_offset_in_part)}."""
    readers = [gguf.GGUFReader(str(p)) for p in paths]
    plan: list[dict] = []
    where: dict[str, tuple[int, int]] = {}
    seen: set[str] = set()
    for si, r in enumerate(readers):
        for t in r.tensors:
            if t.name in seen:
                raise ValueError(f"tensor {t.name} appears in two shards")
            seen.add(t.name)
            ne = [int(x) for x in t.shape]
            where[t.name] = (si, int(t.data_offset))
            if any(t.name.endswith(suf) for suf in EXPERT_SUFFIXES):
                # keep the template's real type/bytes; convert() replaces the
                # dtype/nbytes for the layers it decodes (pack layers only)
                plan.append({"name": t.name, "ne": ne, "dtype": int(t.tensor_type),
                             "nbytes": int(t.n_bytes), "layer": layer_of(t.name)})
            else:
                plan.append({"name": t.name, "ne": ne, "dtype": int(t.tensor_type),
                             "nbytes": int(t.n_bytes), "layer": None})
    return plan, where


def shard_paths(template: Path) -> list[Path]:
    """The template plus its later shards (GGUF multi-part naming 00001-of-000NN)."""
    m = re.match(r"(.*)-(\d+)-of-(\d+)\.gguf$", template.name)
    if not m:
        return [template]
    stem, _, total = m.group(1), m.group(2), int(m.group(3))
    out = []
    for i in range(1, total + 1):
        p = template.with_name(f"{stem}-{i:05d}-of-{total:05d}.gguf")
        if not p.exists():
            raise FileNotFoundError(p)
        out.append(p)
    return out


def copy_kv_fields(reader, skip: set[str], patch: dict[str, str]) -> list[bytes]:
    pseudo = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}  # reader-synthesized, not real KV
    kvs = []
    for name, field in reader.fields.items():
        if name in skip or name in pseudo or name.startswith("split."):
            continue
        if name in patch:
            kvs.append(gguf_string(name) + struct.pack("<I", int(VT.STRING)) + gguf_string(patch[name]))
            continue
        kvs.append(gguf_string(name) + struct.pack("<I", int(field.types[0])) + copy_field_raw(field))
    return kvs


# ------------------------------------------------------------ self-test -----

def self_test() -> None:
    import tempfile

    rng = np.random.default_rng(7)
    ne, nf = 256, 384  # 256x384: IT=16, OT=24
    ok = True

    # 1) decode vs float64 reference across rates (incl. up != gate)
    for ng, nu, nd in ((24, 24, 40), (32, 26, 32), (16, 22, 22), (64, 24, 24), (30, 30, 34)):
        gu = rng.integers(0, 65536, size=(nf // 32, ne // 16, 2, ng)).astype("<u2")
        up = rng.integers(0, 65536, size=(nf // 32, ne // 16, 2, nu)).astype("<u2")
        dn = rng.integers(0, 65536, size=(ne // 32, nf // 16, 2, nd)).astype("<u2")
        blob = (gu.tobytes() + up.tobytes() + dn.tobytes()
                + rng.normal(1.0, 0.1, ne).astype("<f2").tobytes()
                + rng.normal(1.0, 0.1, nf).astype("<f2").tobytes()
                + rng.normal(1.0, 0.1, ne).astype("<f2").tobytes()
                + rng.normal(1.0, 0.1, nf).astype("<f2").tobytes()
                + rng.normal(1.0, 0.1, nf).astype("<f2").tobytes()
                + rng.normal(1.0, 0.1, ne).astype("<f2").tobytes())
        res = check_expert(blob, ne, nf, ng, nu, nd)
        worst = max(r["nmse"] for r in res.values())
        cos_worst = min(r["cosine"] for r in res.values())
        good = worst < 1e-9 and cos_worst > 1.0 - 1e-6
        ok &= good
        print(f"  rates ng={ng} nd={nd}: worst_nmse={worst:.3e} worst_cos={cos_worst:.9f} "
              f"{'OK' if good else 'FAIL'}")

    # 2) KV round-trip against the template reader
    r = gguf.GGUFReader(str(DEFAULT_TEMPLATE))
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "kv_only.gguf"
        kvs = copy_kv_fields(r, skip=set(), patch={})
        w = GGUFWriterStream(out, kvs, [], alignment=32)
        w.finish()
        import gc
        r2 = gguf.GGUFReader(str(out))
        mism: list[str] = []
        pseudo = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}
        for name, field in r.fields.items():
            if name in pseudo:
                continue
            f2 = r2.fields.get(name)
            if f2 is None:
                mism.append(f"{name}: missing")
                continue
            if [int(t) for t in field.types] != [int(t) for t in f2.types]:
                mism.append(f"{name}: types {[int(t) for t in field.types]} vs {[int(t) for t in f2.types]}")
                continue
            try:
                a, b = field.contents(), f2.contents()
            except Exception as exc:
                mism.append(f"{name}: contents error {exc}")
                continue
            if isinstance(a, list) and isinstance(b, list):
                if len(a) != len(b) or any(str(x) != str(y) for x, y in zip(a, b)):
                    mism.append(f"{name}: array len {len(a)} vs {len(b)} or value diff")
            elif a != b:
                mism.append(f"{name}: {a!r} vs {b!r}")
        extra = set(r2.fields) - set(r.fields)
        good = not mism and not extra
        ok &= good
        try:
            del field, f2, a, b
        except NameError:
            pass
        del r2
        gc.collect()
        print(f"  kv round-trip: {len(r.fields)} fields, {len(mism)} mismatches, "
              f"{len(extra)} extra {'OK' if good else 'FAIL'}")
        for m in mism[:10]:
            print("    ", m)
    print("SELF-TEST", "OK" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


# ----------------------------------------------------------------- main -----

def acquire_lock(out_path: Path) -> Path:
    """Refuse a concurrent converter on the same output; take over a stale lock."""
    lock = out_path.with_suffix(out_path.suffix + ".lock")
    for _ in range(2):
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return lock
        except FileExistsError:
            try:
                pid = int(lock.read_text().strip() or "0")
            except (OSError, ValueError):
                pid = 0
            alive = False
            if pid:
                r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                                   capture_output=True, text=True)
                alive = f" {pid} " in r.stdout
            if alive:
                raise SystemExit(f"{out_path.name}: another converter (PID {pid}) is running")
            lock.unlink(missing_ok=True)  # stale
    raise SystemExit(f"{out_path.name}: could not acquire the lock")


def release_lock(lock: Path) -> None:
    try:
        lock.unlink()
    except OSError:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert an STQ .basalt pack to GGUF (see module docstring)")
    ap.add_argument("--pack", type=Path, help="the STQ .basalt pack")
    ap.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--expert-dtype", type=str, default="q8_0", choices=("f16", "q8_0"),
                    help="decoded experts in the intermediate GGUF: f16 (2 B/weight) or "
                         "q8_0 (1.06 B/weight; requantize with llama-quantize --allow-requantize)")
    ap.add_argument("--layers", type=str, default="", help="comma list of layers to decode (default all)")
    ap.add_argument("--check-expert", type=str, default="",
                    help="layer:expert pairs to validate against the float64 reference")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    if args.check_expert and not args.pack:
        ap.error("--check-expert requires --pack")
    if not args.pack and not args.out:
        ap.error("--pack and --out are required (or --self-test)")

    mf = ModelFile(str(args.pack))
    if not mf.verify("meta"):
        raise SystemExit("meta section fails its SHA-256")
    if not mf.verify("experts.layout"):
        raise SystemExit("experts.layout fails its SHA-256")
    if not mf.verify("experts"):
        raise SystemExit("experts section fails its SHA-256")
    meta = json.loads(mf.read("meta"))
    stq_meta = meta.get("stq") or {}
    print("meta.stq:", json.dumps(stq_meta, indent=2)[:800])
    kv = meta.get("gguf_kv") or {}
    try:
        n_expert = int(kv["qwen4exp.expert_count"])
        n_embd = int(kv["qwen4exp.embedding_length"])
        n_ff = int(kv["qwen4exp.expert_feed_forward_length"])
    except KeyError as exc:
        raise SystemExit(f"pack meta.gguf_kv lacks {exc} (unexpected pack layout)") from None
    layout = parse_experts_layout(mf.read("experts.layout").decode("utf-8"))
    print(f"pack: n_embd={n_embd}, n_ff={n_ff}, {n_expert} experts; "
          f"experts.layout covers layers {min(layout)}..{max(layout)}")

    if args.check_expert:
        reader = ExpertSectionReader(mf)
        try:
            for spec in args.check_expert.split(","):
                lay, e = (int(x) for x in spec.split(":"))
                rec = layout[lay]["experts"][e]
                ng, nu, nd = n_from_type(rec["gu"]), n_from_type(rec["up"]), n_from_type(rec["d"])
                blob = reader.read(rec["off"], rec["bytes"])
                res = check_expert(blob, n_embd, n_ff, ng, nu, nd)
                print(f"layer {lay} expert {e}: ng={ng} nd={nd} "
                      + " ".join(f"{k}: nmse={v['nmse']:.3e} cos={v['cosine']:.9f}"
                                 for k, v in res.items()))
        finally:
            reader.close()
        return

    # -- single-instance lock for the (expensive) conversion path
    lock = acquire_lock(args.out)
    try:
        convert(args, mf, layout, n_embd, n_ff, n_expert)
    finally:
        release_lock(lock)


def convert(args, mf: ModelFile, layout: dict, n_embd: int, n_ff: int, n_expert: int) -> None:
    """The fp16/q8_0 intermediate GGUF write (caller holds the lock)."""
    # -- template plan
    t_paths = shard_paths(args.template)
    plan, where = template_plan(t_paths)
    template_readers = [gguf.GGUFReader(str(p)) for p in t_paths]
    alignment = 32
    if "general.alignment" in template_readers[0].fields:
        alignment = int(template_readers[0].fields["general.alignment"].contents())

    kvs = copy_kv_fields(template_readers[0], skip={"general.file_type"},
                         patch={"general.name": "Qwen4-35B-A3B-STQ"})
    want_layers = {int(x) for x in args.layers.split(",")} if args.layers else None
    # expert layers the pack's v8 section covers (complete) get decoded; the rest
    # (e.g. the MTP block's q2_0 experts) fall back to a bit-identical template copy.
    pack_layers = {lay for lay, info in layout.items() if len(info["experts"]) == n_expert}
    template_layers = {t["layer"] for t in plan if t["layer"] is not None}
    layers_to_decode = sorted(template_layers & pack_layers
                              & (want_layers if want_layers is not None else template_layers))
    fallback_copy = sorted(template_layers - pack_layers)
    if fallback_copy:
        print(f"template-copy fallback for expert layers {fallback_copy} "
              f"(not in the pack's experts section)")
    expert_dtype = np.float16 if args.expert_dtype == "f16" else np.uint8
    bytes_per_weight = 2 if expert_dtype == np.float16 else 34 / 32
    expert_ggml_type = int(QType.F16) if expert_dtype == np.float16 else int(QType.Q8_0)
    out_plan = []
    for t in plan:
        if t["layer"] is None:
            out_plan.append(t)
            continue
        lay = t["layer"]
        if want_layers is not None and lay not in want_layers:
            continue
        if lay in pack_layers:
            n_elem = int(np.prod(t["ne"]))
            out_plan.append({"name": t["name"], "ne": t["ne"], "dtype": expert_ggml_type,
                             "nbytes": int(n_elem * bytes_per_weight), "layer": lay})
        else:
            out_plan.append(t)  # keep the template's type and bytes
    print(f"output tensors: {len(out_plan)}; expert layers to decode: {layers_to_decode}")

    # Reorder so each layer's gate/up/down tensors are adjacent: the template
    # groups tensors by kind (all gates, then all ups, then all downs), which
    # would force the decode-on-demand cache to hold ~40 decoded layers
    # (~32 GiB commit). GGUF readers look tensors up by name, so the output
    # order is free to choose.
    _rank = {"ffn_gate_exps.weight": 0, "ffn_up_exps.weight": 1, "ffn_down_exps.weight": 2}
    _experts = [t for t in out_plan if t["layer"] is not None]
    _rest = [t for t in out_plan if t["layer"] is None]
    _experts.sort(key=lambda t: (t["layer"], _rank[next(s for s in _rank if t["name"].endswith(s))]))
    out_plan = _rest + _experts

    w = GGUFWriterStream(args.out, kvs, out_plan, alignment=alignment)
    reader = ExpertSectionReader(mf)
    shard_files = [open(p, "rb") for p in t_paths]
    decoded: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    writes: dict[int, int] = {}
    t0 = time.time()
    try:
        for t in out_plan:
            if t["layer"] is None or t["layer"] not in layers_to_decode:
                si, data_off = where[t["name"]]
                fh = shard_files[si]
                fh.seek(data_off)
                data = fh.read(t["nbytes"])
                if len(data) != t["nbytes"]:
                    raise IOError(f"{t['name']}: short template read")
                w.write_tensor_data(data)
            else:
                lay = t["layer"]
                if lay not in decoded:
                    decoded[lay] = decode_layer_experts(reader, layout[lay], n_embd, n_ff,
                                                        n_expert, args.workers, expert_dtype)
                    print(f"layer {lay}: decoded {n_expert} experts "
                          f"({time.time() - t0:.0f}s elapsed)", flush=True)
                gates, ups, downs = decoded[lay]
                if t["name"].endswith("ffn_gate_exps.weight"):
                    w.write_tensor_data(gates.tobytes())
                elif t["name"].endswith("ffn_up_exps.weight"):
                    w.write_tensor_data(ups.tobytes())
                elif t["name"].endswith("ffn_down_exps.weight"):
                    w.write_tensor_data(downs.tobytes())
                else:
                    raise ValueError(t["name"])
                writes[lay] = writes.get(lay, 0) + 1
                if writes[lay] == 3:
                    decoded.pop(lay)  # all three of this layer's expert tensors written
        w.finish()
    finally:
        reader.close()
        for fh in shard_files:
            fh.close()
    size = args.out.stat().st_size
    print(f"WROTE {args.out} ({size / 2**30:.2f} GiB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
