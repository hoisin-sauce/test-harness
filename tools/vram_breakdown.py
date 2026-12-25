from pathlib import Path

import gguf

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
BASE = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
OURS = ROOT / "buildchain" / "stq_bench" / "qwen4-35b-stq-iq2.gguf"

exp_suf = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
for label, paths in (("baseline", sorted(BASE.glob("*.gguf"))), ("stq-converted", [OURS])):
    tot = ple = exps = 0
    for p in paths:
        for t in gguf.GGUFReader(str(p)).tensors:
            n = int(t.n_bytes)
            tot += n
            if t.name == "per_layer_token_embd.weight":
                ple += n
            elif t.name.endswith(exp_suf):
                exps += n
    GiB = 2**30
    print(f"{label}: total {tot/GiB:.2f} GiB | PLE {ple/GiB:.2f} | routed experts {exps/GiB:.2f} | "
          f"non-PLE {((tot-ple)/GiB):.2f} GiB")
pack = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "STQ" / "Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt"
print("STQ pack meta experts: 7.6465 GiB (from meta.stq.experts_gib)")
