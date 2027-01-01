import sys
from gguf import GGUFReader

p = r"Z:\ivy-harness\research\bench\whack-arch\models\qwen4-35b-a3b-iq2xxs\UD-IQ2_XXS\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
r = GGUFReader(p)
seen = {}
for t in r.tensors:
    n = t.name
    parts = n.split(".")
    suffix = ".".join(parts[2:]) if parts[0] == "blk" else n
    if any(k in n for k in ("ffn", "shexp", "shared")):
        if suffix not in seen:
            seen[suffix] = (tuple(int(x) for x in t.shape), int(t.n_bytes), t.tensor_type)
for suffix, (shape, nbytes, ttype) in sorted(seen.items()):
    print("%-34s %-18s %8.2f MiB  type=%s" % (suffix, str(shape), nbytes / 2**20, ttype))
