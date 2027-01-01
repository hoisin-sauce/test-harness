from pathlib import Path
import json

# 1) fresh file contents in the act suffix + broader phase gate
p = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_twoagent.py")
s = p.read_text(encoding="utf-8")

old = '''            dirs_txt = "\\n".join(f"- {d}" for d in directives) or "- none"
            r3 = chat(EXEC_PORT, [{"role": "system", "content": EXECUTOR_SYS},
                                  {"role": "user", "content": base + f"\\nDIRECTIVES:\\n{dirs_txt}\\n\\nJSON:"}],
                      n_act)'''
new = '''            dirs_txt = "\\n".join(f"- {d}" for d in directives) or "- none"
            # The cached prefix is a snapshot from the start of the run; edits from
            # earlier phases make its anchors stale ("find occurs 0x"). Append the
            # CURRENT file text to the (small) suffix and mark it authoritative.
            cur_files = ph.get("files") or task.get("required_files", [])
            fresh = pack(ws, cur_files, 60000)
            act_msg = (base + "\\nCURRENT FILE CONTENTS (authoritative - use these exact strings for \\"find\\"):\\n"
                       + fresh + f"\\nDIRECTIVES:\\n{dirs_txt}\\n\\nJSON:")
            r3 = chat(EXEC_PORT, [{"role": "system", "content": EXECUTOR_SYS},
                                  {"role": "user", "content": act_msg}],
                      n_act)'''
assert old in s
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")

# 2) broader phase gate driven by the task's phase_tests
q = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_task.py")
t = q.read_text(encoding="utf-8")
old_gate = '''def run_phase_gate(ws: Path) -> dict:
    """Fast per-phase gate: only the task's own visible tests."""
    p = subprocess.run([str(PY), "-m", "pytest", "-q", "-x", "--no-header", "tests/", "-k", "ls_"],
                       cwd=str(ws), capture_output=True, text=True, timeout=300)
    return {"exit": p.returncode, "tail": (p.stdout or "").strip().splitlines()[-2:]}'''
new_gate = '''def run_phase_gate(ws: Path, targets: list[str] | None = None) -> dict:
    """Per-phase gate: the task's visible tests plus the existing tests that the
    task's files can plausibly break, so a regression is caught in the phase that
    caused it rather than only at the end."""
    args = [str(PY), "-m", "pytest", "-q", "-x", "--no-header"]
    targets = targets or ["tests/"]
    args += targets
    p = subprocess.run(args, cwd=str(ws), capture_output=True, text=True, timeout=600)
    return {"exit": p.returncode, "tail": (p.stdout or "").strip().splitlines()[-2:]}'''
assert old_gate in t
t = t.replace(old_gate, new_gate)
# repair also on visible regressions
t = t.replace('''    if (args.mode == "agent" and args.planner == "model" and not gates.get("hidden", {}).get("exit", 0) == 0):''',
'''    if (args.mode == "agent" and args.planner == "model" and
            (gates.get("hidden", {}).get("exit", 0) != 0 or gates.get("visible", {}).get("exit", 0) != 0)):''')
q.write_text(t, encoding="utf-8")

# 3) LS3 phase_tests
tj = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\longscope\ls3\task.json")
task = json.loads(tj.read_text(encoding="utf-8"))
task["phase_tests"] = ["tests/test_ls_visible_test_ls3_api.py",
                       "tests/test_research_cache.py",
                       "tests/test_research_base.py"]
tj.write_text(json.dumps(task, indent=2), encoding="utf-8")

print("fresh anchors in act suffix; broader phase gate; repair on visible regressions")
