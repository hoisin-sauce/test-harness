import collections
from pathlib import Path

import gguf

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
BASE = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
OURS = ROOT / "buildchain" / "stq_bench" / "qwen4-35b-stq-iq2.gguf"

base = {}
for p in sorted(BASE.glob("*.gguf")):
    for t in gguf.GGUFReader(str(p)).tensors:
        base[t.name] = (int(t.tensor_type), int(t.n_bytes))
ours = {t.name: (int(t.tensor_type), int(t.n_bytes)) for t in gguf.GGUFReader(str(OURS)).tensors}

diff = [(n, base[n], ours[n]) for n in ours if n in base and base[n] != ours[n]]
print("type/nbytes mismatches:", len(diff))
cb, co = collections.Counter(v[0] for v in base.values()), collections.Counter(v[0] for v in ours.values())
print("baseline types:", dict(sorted(cb.items())))
print("ours     types:", dict(sorted(co.items())))
for n, b, o in diff[:15]:
    print("  ", n, "base", b, "ours", o)
