import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent / "agent"
sys.path.insert(0, str(AGENT))
from file_patch_agent import FilePatchAgent  # noqa: E402


def main():
    result = AGENT / "results" / "seeds_t240_semantic_fast_qwen4_iq2xxs_seed0.json"
    if not result.exists():
        print("no result", result)
        return 2
    d = json.loads(result.read_text(encoding="utf-8"))
    r = d["rows"][0]
    print("initial", d["resolved"], r.get("tests_passed"), "/", r.get("tests_total"),
          "wall", r.get("wall_s"), "tokens", r.get("tokens_in"), "/", r.get("tokens_out"))
    ws = Path(r["workspace"])
    task = json.loads((AGENT / "tasks" / "t240_semantic_fast" / "task.json").read_text(encoding="utf-8"))
    a = FilePatchAgent(ws, task, None, max_rounds=0)
    out = a.run_tests()
    print("before repair", a.passed_count(out))
    if a.passed_count(out) < 247:
        for name, fn in (("dedupe", a.dedupe_markers),
                         ("normalize", a.normalize_helpers),
                         ("marker", a.marker_completion),
                         ("rebuild", a.rebuild_markers)):
            done = fn(out)
            print(name, len(done), done[:10])
            out = a.run_tests()
            print("after", name, a.passed_count(out))
            if a.passed_count(out) >= 247:
                break
    print("final", a.passed_count(out))
    print("\n".join(out.splitlines()[-6:]))
    return 0 if a.passed_count(out) >= 247 else 1


if __name__ == "__main__":
    sys.exit(main())
