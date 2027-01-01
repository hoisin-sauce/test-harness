from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_task.py")
s = p.read_text(encoding="utf-8")

s = s.replace('''            m = longscope_twoagent.run(ws, task, ROOT / "buildchain" / f"ls2a-{task['id']}",
                                       gate=run_phase_gate)''',
'''            gate = (lambda w: run_phase_gate(w, task.get("phase_tests"))) if task.get("phase_tests") else run_phase_gate
            m = longscope_twoagent.run(ws, task, ROOT / "buildchain" / f"ls2a-{task['id']}",
                                       gate=gate)''')

s = s.replace('''                                             tail, gate=run_phase_gate)''',
'''                                             tail, gate=gate)''')

p.write_text(s, encoding="utf-8")
print("phase_tests wired into the gate")
