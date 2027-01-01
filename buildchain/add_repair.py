from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_twoagent.py")
s = p.read_text(encoding="utf-8")

# 1. planner retry when the plan comes back empty/unparsable
old = '''        planned = json_obj(rp.get("content") or "")
        out["goal_plan_raw"] = (rp.get("content") or "")[:400]'''
new = '''        planned = json_obj(rp.get("content") or "")
        if not planned:
            rp = chat(PLAN_PORT, [{"role": "system", "content": PLAN_PHASES_SYS},
                                  {"role": "user", "content": f"TASK:\\n{spec}\\n\\nFILES (cover all):\\n{files_list}\\n\\n"
                                   "Return the JSON now. Nothing else."}], n_plan)
            planned = json_obj(rp.get("content") or "")
            tp = rp.get("timings", tp)
        out["goal_plan_raw"] = (rp.get("content") or "")[:400]'''
assert old in s
s = s.replace(old, new)

# 2. repair pass: one extra act call driven by a visible failure message
s = s.rstrip() + '''


def repair_once(ws: Path, task: dict, log: Path, hint: str, gate=None, n_act: int = 3500) -> dict:
    """One extra executor pass driven by an observed final-gate failure."""
    proc = start(EXEC_PORT, 40960, EXEC_MODEL, EXEC_PLE, log.with_name(log.stem + "-repair.log"))
    out = {"protocol": "repair", "calls": [], "applied": [], "rejected": []}
    try:
        prefix = pack(ws, task.get("required_files", []))
        spec = "\\n".join(task.get("spec", []))
        msg = (f"{prefix}\\n\\nTASK:\\n{spec}\\n\\n"
               f"A hidden acceptance test failed:\\n{hint}\\n\\n"
               "Fix the implementation in the files above. Reply with the JSON edits object. JSON:")
        r = chat(EXEC_PORT, [{"role": "system", "content": EXECUTOR_SYS},
                             {"role": "user", "content": msg}], n_act)
        t = r.get("timings", {})
        patch = json_obj(r.get("content") or "") or {}
        applied, rejected = apply_edits(ws, patch.get("edits") or [])
        g = gate(ws) if gate else None
        out["calls"].append({"stage": "repair-act", "role": "executor",
                             "prompt_n": t.get("prompt_n"), "predicted_n": t.get("predicted_n"),
                             "applied": applied, "rejected": rejected,
                             "raw": (r.get("content") or "")[:250]})
        out["applied"], out["rejected"], out["gate"] = applied, rejected, g
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        time.sleep(2)
'''
p.write_text(s, encoding="utf-8")
print("planner retry + repair pass added")
