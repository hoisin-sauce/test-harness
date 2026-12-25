"""Bitwise comparison: converted STQ GGUF vs baseline UD-IQ2_XXS shards.

For every tensor name present in the converted model: compare SHA-256 of the
raw bytes against the baseline tensor. Also list KV keys that differ.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import gguf

BENCH = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\stq_bench")
BASE = Path(r"Z:\ivy-harness\research\bench\whack-arch\models\qwen4-35b-a3b-iq2xxs\UD-IQ2_XXS")
OURS = BENCH / "qwen4-35b-stq-iq2.gguf"


def tensor_hashes(reader, path):
    out = {}
    f = open(path, "rb")
    for t in reader.tensors:
        f.seek(int(t.data_offset))
        h = hashlib.sha256()
        left = int(t.n_bytes)
        while left:
            b = f.read(min(64 << 20, left))
            h.update(b)
            left -= len(b)
        out[t.name] = (h.hexdigest(), int(t.n_bytes))
    f.close()
    return out


def main():
    r_ours = gguf.GGUFReader(str(OURS))
    h_ours = tensor_hashes(r_ours, OURS)
    base = {}
    base_paths = sorted(BASE.glob("*.gguf"))
    base_readers = []
    for p in base_paths:
        r = gguf.GGUFReader(str(p))
        base_readers.append(r)
        base.update(tensor_hashes(r, p))
    print("tensors: ours", len(h_ours), "baseline", len(base))
    only_ours = sorted(set(h_ours) - set(base))
    only_base = sorted(set(base) - set(h_ours))
    print("only in ours:", only_ours[:5], "only in baseline:", only_base[:5])

    same, diff = [], []
    for name, (h, nb) in h_ours.items():
        if name not in base:
            continue
        if base[name][0] == h and base[name][1] == nb:
            same.append(name)
        else:
            diff.append(name)
    print(f"identical: {len(same)}  differing: {len(diff)}")
    print("differing tensors (first 20):")
    for n in diff[:20]:
        print("  ", n)
    # classify differing: expert layers 0..39?
    odd = [n for n in diff if not (n.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"))
                                  and int(n.split('.')[1]) < 40)]
    print("differing tensors OUTSIDE routed experts layers 0-39:", odd[:10], "count", len(odd))
    # KV diff (ignore split.* / GGUF.* pseudo)
    fo = {k: v for k, v in r_ours.fields.items() if not k.startswith(("GGUF.", "split."))}
    fb = {}
    for r in base_readers:
        for k, v in r.fields.items():
            if not k.startswith(("GGUF.", "split.")):
                fb[k] = v
    kv_diff = []
    for k in sorted(set(fo) | set(fb)):
        if k not in fo:
            kv_diff.append(f"only baseline: {k}")
        elif k not in fb:
            kv_diff.append(f"only ours: {k}")
        else:
            a, b = fo[k].contents(), fb[k].contents()
            if isinstance(a, list) and isinstance(b, list):
                same_kv = len(a) == len(b) and all(str(x) == str(y) for x, y in zip(a, b))
            else:
                same_kv = a == b
            if not same_kv:
                kv_diff.append(f"changed: {k}")
    print("KV differences:")
    for d in kv_diff[:20]:
        print("  ", d)


if __name__ == "__main__":
    main()
