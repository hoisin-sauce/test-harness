import sys
from collections import Counter, defaultdict
from pathlib import Path

SRC = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\llama.cpp-mistral5\gguf-py")
sys.path.insert(0, str(SRC))
import gguf

path = Path(sys.argv[1])
r = gguf.GGUFReader(str(path))
print("file", path, "size", path.stat().st_size)
for key in [
    "general.architecture", "general.name",
    ".block_count", ".context_length", ".embedding_length",
    ".expert_count", ".expert_used_count", ".expert_shared_count",
    ".expert_feed_forward_length", ".expert_latent_length",
    ".attention.head_count", ".attention.head_count_kv",
    ".attention.key_length", ".indexer.top_k",
    ".nextn_predict_layers", ".ssm.conv_kernel", ".ssm.inner_size",
    ".ssm.state_size", ".ssm.time_step_rank", ".ssm.householder_count",
    ".rope.freq_base", ".vocab_size",
]:
    found = None
    for k, f in r.fields.items():
        if k.endswith(key) or k == key.lstrip("."):
            try:
                v = f.contents()
                found = (k, v if len(str(v)) < 200 else str(v)[:200] + "...")
            except Exception as e:
                found = (k, f"ERR {e}")
            break
    if found:
        print("META", found)

tot = 0
by_type = defaultdict(int)
by_class = defaultdict(int)
exp_count = 0
exp_bytes = 0
names = Counter()
for t in r.tensors:
    nb = int(t.n_bytes)
    tot += nb
    tn = gguf.GGMLQuantizationType(t.tensor_type).name
    by_type[tn] += nb
    n = t.name
    if ("_exps" in n or "expert" in n) and not any(x in n for x in ("gate_inp", "shexp", "latent")):
        cls = "routed_expert_weights"
        exp_count += 1
        exp_bytes += nb
    elif "shexp" in n:
        cls = "shared_expert"
    elif "expert" in n or "gate_inp" in n or "exp_probs" in n:
        cls = "router_or_other_expert_meta"
    elif "token_embd" in n or "output" in n:
        cls = "embeddings_output"
    elif "ssm" in n or "conv" in n:
        cls = "gdp_ssm"
    elif "indexer" in n:
        cls = "dsa_indexer"
    elif "attn" in n:
        cls = "attention"
    elif "ffn" in n:
        cls = "dense_ffn"
    elif "mtp" in n or "nextn" in n:
        cls = "mtp"
    else:
        cls = "other"
    by_class[cls] += nb
    names[cls] += 1
print("tensors", len(r.tensors), "total_GB", round(tot / 1e9, 2), "total_GiB", round(tot / 2**30, 2))
print("by_class:")
for k, v in sorted(by_class.items(), key=lambda kv: -kv[1]):
    print(f"  {k:28s} {names[k]:5d} tensors  {v/1e9:8.2f} GB  {v/2**30:8.2f} GiB")
print("by_type:")
for k, v in sorted(by_type.items(), key=lambda kv: -kv[1]):
    print(f"  {k:12s} {v/1e9:8.2f} GB  {v/2**30:8.2f} GiB")
print("routed expert tensors", exp_count, "bytes GB", round(exp_bytes / 1e9, 2), "GiB", round(exp_bytes / 2**30, 2))
print("sample tensor names:", [t.name for t in r.tensors[:20]])
print("mtp/nextn tensors:", [t.name for t in r.tensors if "mtp" in t.name or "nextn" in t.name][:20])
print("expert tensor samples:", [t.name for t in r.tensors if "expert" in t.name][:20])
