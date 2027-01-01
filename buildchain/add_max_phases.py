from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_task.py")
s = p.read_text(encoding="utf-8")
s = s.replace('ap.add_argument("--plan-file", default=None)', 'ap.add_argument("--plan-file", default=None)\n    ap.add_argument("--max-phases", type=int, default=None)')
s = s.replace('''            m = longscope_twoagent.run(ws, task, ROOT / "buildchain" / f"ls2a-{task['id']}",
                                       gate=gate)''',
'''            m = longscope_twoagent.run(ws, task, ROOT / "buildchain" / f"ls2a-{task['id']}",
                                       gate=gate, max_phases=args.max_phases)''')
p.write_text(s, encoding="utf-8")
print("--max-phases wired")
