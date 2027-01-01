from pathlib import Path

# 1) the phase gate must expose the assertion line, not just the summary
q = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_task.py")
t = q.read_text(encoding="utf-8")
t = t.replace('''    p = subprocess.run(args, cwd=str(ws), capture_output=True, text=True, timeout=600)
    return {"exit": p.returncode, "tail": (p.stdout or "").strip().splitlines()[-2:]}''',
'''    p = subprocess.run(args, cwd=str(ws), capture_output=True, text=True, timeout=600)
    lines = (p.stdout or "").strip().splitlines()
    # keep the assertion lines so the executor can act on them
    keep = [l for l in lines if l.startswith(("E ", ">", "FAILED", "assert"))]
    tail = (keep[-8:] if keep else lines[-4:])
    return {"exit": p.returncode, "tail": tail[-10:], "last": lines[-1] if lines else ""}''')
q.write_text(t, encoding="utf-8")

# 2) per-phase repair: if the gate fails, feed the assertion back and retry twice
p = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_twoagent.py")
s = p.read_text(encoding="utf-8")
old = '''            g = gate(ws) if gate else None
            out["calls"].append({"stage": f"phase{ph.get('id')}-act", "role": "executor",'''
new = '''            g = gate(ws) if gate else None
            # per-phase repair: the gate's assertion line goes back to the executor
            attempts = 0
            while g is not None and g.get("exit", 0) != 0 and attempts < 2:
                attempts += 1
                hint = "\\n".join((g.get("tail") or [])[-6:]) or g.get("last") or "tests failed"
                rr = chat(EXEC_PORT, [{"role": "system", "content": EXECUTOR_SYS},
                                      {"role": "user", "content": base +
                                       f"\\nDIRECTIVES:\\n{dirs_txt}\\n\\n"
                                       f"THE PHASE TESTS FAILED:\\n{hint}\\n\\n"
                                       "Fix the implementation so those tests pass. JSON edits:"}],
                          n_act)
                pr = json_obj(rr.get("content") or "") or {"edits": salvage_edits(rr.get("content") or "")}
                a3, r3j = apply_edits(ws, pr.get("edits") or [])
                g = gate(ws) if gate else None
                out["calls"].append({"stage": f"phase{ph.get('id')}-repair{attempts}", "role": "executor",
                                     "prompt_n": (rr.get("timings") or {}).get("prompt_n"),
                                     "predicted_n": (rr.get("timings") or {}).get("predicted_n"),
                                     "applied": a3, "rejected": r3j,
                                     "gate": g, "hint": hint[:200]})
                applied = applied + a3
            out["calls"].append({"stage": f"phase{ph.get('id')}-act", "role": "executor",'''
assert old in s
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("per-phase repair loop wired")
