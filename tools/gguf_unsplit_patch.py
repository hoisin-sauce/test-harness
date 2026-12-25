"""Patch split.* KV values in a GGUF header in place: set split.count = 1 so
llama.cpp treats a single-file model with copied shard metadata as unsplit.
Usage: python tools/gguf_unsplit_patch.py MODEL.gguf
"""
import struct
import sys
from pathlib import Path

WIDTHS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def rstr(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8')


def main() -> None:
    p = Path(sys.argv[1])
    with open(p, 'r+b') as f:
        f.read(4)
        struct.unpack('<I', f.read(4))
        nt, nk = struct.unpack('<QQ', f.read(16))
        for _ in range(nk):
            key_pos = f.tell()
            key = rstr(f)
            vt = struct.unpack('<I', f.read(4))[0]
            val_pos = f.tell()
            if vt == 9:
                st = struct.unpack('<I', f.read(4))[0]
                cnt_pos = f.tell()
                cnt = struct.unpack('<Q', f.read(8))[0]
                if st == 8:
                    for _ in range(cnt):
                        ln = struct.unpack('<Q', f.read(8))[0]
                        f.seek(ln, 1)
                else:
                    f.seek(cnt * WIDTHS.get(st, 1), 1)
                continue
            if vt == 8:
                ln = struct.unpack('<Q', f.read(8))[0]
                f.seek(ln, 1)
                continue
            f.seek(WIDTHS.get(vt, 0), 1)
            if key == 'split.count' and vt in (10, 4, 2):
                width = {10: ('<Q', 8), 4: ('<I', 4), 2: ('<H', 2)}[vt]
                f.seek(val_pos)
                f.write(struct.pack(width[0], 1))
                print(f'patched {key}: -> 1 ({width[1]} B)')
            elif key.startswith('split.'):
                print(f'left {key} (type {vt})')
        f.flush()
    print('OK:', p)


if __name__ == '__main__':
    main()
