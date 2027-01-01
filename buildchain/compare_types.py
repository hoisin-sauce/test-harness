import sys
from collections import Counter
from gguf import GGUFReader

BASE = r"Z:\ivy-harness\research\bench\whack-arch\models\qwen4-35b-a3b-iq2xxs"
FILES = {
    "XXS": BASE + r"\UD-IQ2_XXS\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
    "S": BASE + r"\UD-IQ2_S\Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
}

for name, path in FILES.items():
    r = GGUFReader(path)
    print("===", name)
    by_kind = {}
    for t in r.tensors:
        n = t.name
        if "exps" in n:
            kind = "experts"
        elif "attn" in n or "linear_attn" in n or "hc_" in n or "shexp" in n:
            kind = "attn/other"
        else:
            kind = "rest"
        by_kind.setdefault(kind, Counter())[t.tensor_type.name] += 1
    for kind, c in by_kind.items():
        print(f"  {kind:12s}", dict(c))
    tot = sum(int(t.n_bytes) for t in r.tensors)
    exp = sum(int(t.n_bytes) for t in r.tensors if "exps" in t.name)
    print(f"  bytes total {tot/2**30:.2f} GiB, experts {exp/2**30:.2f} GiB")
