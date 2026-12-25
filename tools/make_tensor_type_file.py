"""Emit a llama-quantize --tensor-type-file for the STQ fp16 intermediate.

Every tensor maps to what it should be in the final model:
- decoded routed experts (blk.N.ffn_{gate,up}_exps, N<40) -> iq2_xxs
- down experts -> iq2_xs
- everything else (incl. the template-copied blk.40 fallback) -> its current type
so llama-quantize leaves already-correct tensors untouched (same-type skip).

Usage: python tools/make_tensor_type_file.py FP16.gguf OUT.txt
"""
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TYPE_NAMES = {
    0: 'f32', 1: 'f16', 2: 'q4_0', 3: 'q4_1', 6: 'q5_0', 7: 'q5_1', 8: 'q8_0',
    9: 'q8_1', 10: 'q2_K', 11: 'q3_K', 12: 'q4_K', 13: 'q5_K', 14: 'q6_K', 15: 'q8_K',
    16: 'iq2_xxs', 17: 'iq2_xs', 18: 'iq3_xxs', 19: 'iq1_s', 20: 'iq4_nl', 21: 'iq3_s',
    22: 'iq2_s', 23: 'iq2_m', 24: 'iq4_xs', 25: 'i8', 26: 'i16', 27: 'i32', 28: 'i64',
    29: 'f64', 30: 'bf16',
}
WIDTHS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def rstr(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8')


def main():
    src, dst = sys.argv[1], sys.argv[2]
    # baseline-matched expert types: copy each expert tensor's type from the
    # baseline UD-IQ2_XXS shards (Unsloth Dynamic mixes types per layer).
    match_baseline = "--uniform" not in sys.argv
    base_types = {}
    if match_baseline:
        import gguf
        tdir = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
        for p in sorted(tdir.glob("*.gguf")):
            r = gguf.GGUFReader(str(p))
            for t in r.tensors:
                if t.name.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")):
                    base_types[t.name] = TYPE_NAMES[int(t.tensor_type)]
    lines = []
    with open(src, 'rb') as f:
        f.read(4)
        struct.unpack('<I', f.read(4))
        nt, nk = struct.unpack('<QQ', f.read(16))
        for _ in range(nk):
            rstr(f)
            vt = struct.unpack('<I', f.read(4))[0]
            if vt == 9:
                st = struct.unpack('<I', f.read(4))[0]
                cnt = struct.unpack('<Q', f.read(8))[0]
                if st == 8:
                    for _ in range(cnt):
                        ln = struct.unpack('<Q', f.read(8))[0]
                        f.seek(ln, 1)
                else:
                    f.seek(cnt * WIDTHS.get(st, 1), 1)
            elif vt == 8:
                ln = struct.unpack('<Q', f.read(8))[0]
                f.seek(ln, 1)
            else:
                f.seek(WIDTHS.get(vt, 0), 1)
        for _ in range(nt):
            name = rstr(f)
            nd = struct.unpack('<I', f.read(4))[0]
            f.seek(8 * nd, 1)
            typ = struct.unpack('<I', f.read(4))[0]
            f.seek(8, 1)
            target = TYPE_NAMES[typ]
            if name.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")):
                layer = int(name.split('.')[1])
                if layer < 40 and target == 'q8_0':  # the STQ-decoded expert tensors
                    if match_baseline:
                        target = base_types.get(name, target)
                    elif name.endswith('ffn_down_exps.weight'):
                        target = 'iq2_xs'
                    else:
                        target = 'iq2_xxs'
            lines.append(f'{name}={target}')
    with open(dst, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    from collections import Counter
    print('wrote', dst, len(lines), 'entries:', dict(Counter(l.split('=')[1] for l in lines)))


if __name__ == '__main__':
    main()
