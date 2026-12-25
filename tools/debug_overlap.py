"""Show exactly where two consecutive rendered prompts diverge."""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
files = sorted(d.glob("prompt_*.json"))
i = int(sys.argv[2]) if len(sys.argv) > 2 else 0


def render(f):
    msgs = json.loads(f.read_text(encoding="utf-8"))
    return msgs[0]["content"] + "\n" + msgs[1]["content"]


a = render(files[i])
b = render(files[i + 1])
n = min(len(a), len(b))
k = 0
while k < n and a[k] == b[k]:
    k += 1
print(f"file {files[i].name} -> {files[i+1].name}")
print(f"len a={len(a)} b={len(b)}  lcp={k}")
lo = max(0, k - 160)
print("\n--- common tail (last 160 chars before divergence) ---")
print(repr(a[lo:k]))
print("\n--- a continues ---")
print(repr(a[k:k + 200]))
print("\n--- b continues ---")
print(repr(b[k:k + 200]))
