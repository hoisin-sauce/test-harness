from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_twoagent.py")
s = p.read_text(encoding="utf-8")

# 1. planner via /v1/chat/completions so the model's template is applied
s = s.replace('''def json_obj(text: str):''', '''def chat_msgs(port: int, messages: list[dict], n_predict: int, timeout: int = 3600) -> dict:
    body = {"messages": messages, "n_predict": n_predict, "temperature": 0.0, "top_k": 1,
            "stream": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read().decode())
    txt = (d.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    return {"content": txt, "timings": d.get("timings", {})}


def json_obj(text: str):''', 1)

# 2. bigger caps, raw capture, syntax check, one JSON retry
s = s.replace("def run(ws: Path, task: dict, log: Path, max_phases: int | None = None,\n        gate=None, n_plan: int = 700, n_act: int = 2400) -> dict:",
              "def run(ws: Path, task: dict, log: Path, max_phases: int | None = None,\n        gate=None, n_plan: int = 1200, n_act: int = 8000) -> dict:")

s = s.replace('''        rp = chat(PLAN_PORT, f"{PLAN_PHASES_SYS}\\n\\nTASK:\\n{spec}\\n\\nJSON:\\n", 900, cache=False)''',
'''        rp = chat_msgs(PLAN_PORT, [{"role": "system", "content": PLAN_PHASES_SYS},
                                   {"role": "user", "content": f"TASK:\\n{spec}\\n\\nFILES (cover all):\\n" +
                                    "\\n".join(f"- {f}" for f in task.get("required_files", []))}],
                       n_plan)''')

s = s.replace('''        out["calls"].append({"stage": "plan-phases", "role": "planner",
                             "prompt_n": tp.get("prompt_n"), "predicted_n": tp.get("predicted_n")})''',
'''        out["calls"].append({"stage": "plan-phases", "role": "planner",
                             "prompt_n": tp.get("prompt_n"), "predicted_n": tp.get("predicted_n"),
                             "raw": (rp.get("content") or "")[:300]})''')

s = s.replace('''            r1 = chat(EXEC_PORT, pre + "\\nWhat do you need to know? JSON:\\n", n_plan)
            t1 = r1.get("timings", {})
            unk = json_obj(r1.get("content") or "") or {}''',
'''            r1 = chat(EXEC_PORT, pre + "\\nWhat do you need to know? JSON:\\n", n_plan)
            t1 = r1.get("timings", {})
            unk = json_obj(r1.get("content") or "")
            if unk is None:
                r1 = chat(EXEC_PORT, pre + "\\nReturn ONLY a JSON object with an keys 'unknowns' array.\\n", 600)
                unk = json_obj(r1.get("content") or "") or {}
            unk = unk or {}''')

s = s.replace('''            r2 = chat(PLAN_PORT, f"{PLAN_SYS}\\n\\nTASK:\\n{spec}\\n\\nPHASE {ph.get('id')}: {ph.get('goal')}\\n"
                                 f"\\nEXECUTOR QUESTIONS:\\n" + "\\n".join(f"- {u}" for u in unknowns) + "\\n\\nJSON:\\n",
                      n_plan, cache=False)
            t2 = r2.get("timings", {})
            pl = json_obj(r2.get("content") or "") or {}''',
'''            r2 = chat_msgs(PLAN_PORT, [{"role": "system", "content": PLAN_SYS},
                                       {"role": "user", "content":
                                        f"TASK:\\n{spec}\\n\\nPHASE {ph.get('id')}: {ph.get('goal')}\\n\\n"
                                        "EXECUTOR QUESTIONS:\\n" + "\\n".join(f"- {u}" for u in unknowns)}],
                           n_plan)
            t2 = r2.get("timings", {})
            pl = json_obj(r2.get("content") or "") or {}''')

s = s.replace('''            r3 = chat(EXEC_PORT, pre + "\\nPLANNER DIRECTIVES:\\n" + "\\n".join(f"- {d}" for d in directives) +
                      "\\n\\nEmit the patch JSON:\\n", n_act)
            t3 = r3.get("timings", {})
            patch = json_obj(r3.get("content") or "") or {}
            applied = []''',
'''            r3 = chat(EXEC_PORT, pre + "\\nPLANNER DIRECTIVES:\\n" + "\\n".join(f"- {d}" for d in directives) +
                      "\\n\\nEmit the patch JSON:\\n", n_act)
            t3 = r3.get("timings", {})
            patch = json_obj(r3.get("content") or "")
            if patch is None:
                r3 = chat(EXEC_PORT, pre + "\\nReturn ONLY the JSON object with a 'files' array of full file contents.\\n", n_act)
                patch = json_obj(r3.get("content") or "") or {}
            patch = patch or {}
            applied, rejected = [], []''')

s = s.replace('''                dst = ws / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(f.get("content") or "", encoding="utf-8")
                applied.append(rel)
            g = gate(ws) if gate else None''',
'''                body = f.get("content") or ""
                if rel.endswith(".py"):
                    try:
                        compile(body, rel, "exec")
                    except SyntaxError:
                        rejected.append(rel)
                        continue
                dst = ws / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(body, encoding="utf-8")
                applied.append(rel)
            g = gate(ws) if gate else None''')

s = s.replace('''                                 "applied": applied, "gate": g})
            out["phases"].append({"phase": ph.get("id"), "unknowns": unknowns,
                                  "directives": directives, "applied": applied, "gate": g})''',
'''                                 "applied": applied, "rejected": rejected, "gate": g,
                                 "raw": (r3.get("content") or "")[:300]})
            out["phases"].append({"phase": ph.get("id"), "unknowns": unknowns,
                                  "directives": directives, "applied": applied,
                                  "rejected": rejected, "gate": g})''')

p.write_text(s, encoding="utf-8")
print("harness hardened: chat API for planner, bigger caps, JSON retry, syntax guard")
