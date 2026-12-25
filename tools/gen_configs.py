"""Generate the config files for the remaining speed-lever experiments."""
import json
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
OUT = ROOT / "buildchain"
MDIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs"
XXS = str(MDIR / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
PLE = str(MDIR / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf")
IQ2S = str(MDIR / "UD-IQ2_S" / "Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf")
OURS = str(ROOT / "buildchain" / "build-hip-9b2-bundle-mmq" / "llama-server.exe")
BASE = str(ROOT / "tools" / "llama-b13077-rocm" / "llama-server.exe")
BUNDLE = str(ROOT / "buildchain" / "build-hip-9b2-bundle" / "llama-server.exe")


def base_cfg(label, **kw):
    c = {"label": label, "exe": "base", "ub": 256, "n_predict": 128,
         "model": XXS, "ple": PLE, "ctx": 32768, "chars": 12000,
         "spec": "draft-mtp"}
    c.update(kw)
    return c


# 1. MTP depth at -ub 256
json.dump([base_cfg("depth%d" % d, draft_n=d) for d in (1, 2, 3, 4, 5)],
          open(OUT / "mtp-depth.json", "w"), indent=1)

# 2. Engine 3-arm at -ub 256
three = base_cfg("eng-ab3", arms={"base": BASE, "bundle": BUNDLE, "mmq": OURS})
json.dump([three], open(OUT / "ab3-ub256.json", "w"), indent=1)

# 3. ub fine-tune
json.dump([base_cfg("ub%d" % u, ub=u) for u in (192, 320, 384)],
          open(OUT / "ubfine.json", "w"), indent=1)

# 4. CPU thread count
json.dump([base_cfg("t%d" % t, threads=t) for t in (4, 8, 16)],
          open(OUT / "threads.json", "w"), indent=1)

# 5. top-k on IQ2_S
json.dump([base_cfg("iq2s-topk%d" % k, model=IQ2S, topk=k) for k in (8, 6, 4)],
          open(OUT / "topk-iq2s.json", "w"), indent=1)

# 6. long context with IQ2_S for the winner (filled in later if it wins)
print("wrote configs to", OUT)
