import json
import sys
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
FILES = {
    "35B IQ2_M": ROOT / "agent" / "results" / "seeds_t240_semantic_35b_seed0.json",
    "Qwen4 IQ2_XXS": ROOT / "agent" / "results" / "seeds_t240_semantic_qwen4_iq2xxs_seed0.json",
}


def metrics(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    r = d["rows"][0]
    fl = r.get("file_log", [])
    return {
        "resolved": bool(r.get("resolved")),
        "tests": f"{r.get('tests_passed')}/{r.get('tests_total')}",
        "wall_s": float(r.get("wall_s") or 0),
        "tokens_in": int(r.get("tokens_in") or 0),
        "tokens_out": int(r.get("tokens_out") or 0),
        "dedupe": sum(1 for e in fl if e.get("dedupe") and e.get("ok")),
        "normalize": sum(1 for e in fl if e.get("normalization") and e.get("ok")),
        "rebuild": sum(1 for e in fl if e.get("rebuild") and e.get("ok")),
        "marker": sum(1 for e in fl if e.get("completion") and e.get("ok")
                      and not (e.get("dedupe") or e.get("normalization") or e.get("rebuild"))),
        "fallback": sum(1 for e in fl if e.get("fallback") and e.get("ok")),
        "steps_ok": sum(1 for e in fl if e.get("step") and e.get("ok")),
        "steps_fail": sum(1 for e in fl if e.get("step") and not e.get("ok")),
        "plans_ok": sum(1 for e in fl if e.get("plan") and e.get("ok")),
        "plans_fail": sum(1 for e in fl if e.get("plan") and not e.get("ok")),
        "workspace": r.get("workspace"),
    }


def main():
    rows = []
    for name, path in FILES.items():
        if not path.exists():
            print(name, "MISSING", path)
            continue
        rows.append((name, metrics(path)))
    if not rows:
        return 1
    keys = ["resolved", "tests", "wall_s", "tokens_in", "tokens_out",
            "dedupe", "normalize", "rebuild", "marker", "fallback",
            "steps_ok", "steps_fail", "plans_ok", "plans_fail"]
    print(f"{'metric':<14}" + "".join(f"{n:<22}" for n, _ in rows))
    for k in keys:
        print(f"{k:<14}" + "".join(f"{str(m[k]):<22}" for _, m in rows))
    for name, m in rows:
        wall = m["wall_s"] or 1
        print(f"\n{name}")
        print("  per step: %.1f s, %.0f input tokens, %.0f output tokens"
              % (wall / 239, m["tokens_in"] / 239, m["tokens_out"] / 239))
        print("  workspace:", m["workspace"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
