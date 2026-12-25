import collections
import sys
from pathlib import Path

import gguf

root = Path(r"Z:\ivy-harness\research\bench\whack-arch\models\qwen4-35b-a3b-iq2xxs\UD-IQ2_XXS")
cnt = collections.Counter()
for p in sorted(root.glob("*.gguf")):
    r = gguf.GGUFReader(str(p))
    for t in r.tensors:
        if t.name.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")):
            kind = "gate" if "gate" in t.name else ("up" if "up" in t.name else "down")
            cnt[(kind, int(t.tensor_type))] += 1
print("baseline expert tensor types (kind, ggml type id): count")
for k, v in sorted(cnt.items()):
    print(" ", k, v)
