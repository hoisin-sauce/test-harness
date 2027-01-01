from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_twoagent.py")
s = p.read_text(encoding="utf-8")

# One system prompt for the executor so every call shares the same rendered prefix.
s = s.replace('''SURVEY_SYS = """You are the EXECUTOR looking at the full repository context.
For the requested phase reply with ONE JSON object and nothing else:
{"unknowns":["at most 3 short questions whose answers are not in the context"]}
If you need nothing, reply {"unknowns":[]}. No prose."""''',
'''EXECUTOR_SYS = """You are the EXECUTOR with the full repository context.
The user message states the PHASE and then either SURVEY or DIRECTIVES.
- SURVEY: reply with ONE JSON object {"unknowns":[up to 3 short questions not answerable from the context]}.
- DIRECTIVES: apply them and reply with ONE JSON object
  {"edits":[{"path":"relative/path.py","find":"EXACT existing text","replace":"new text"}],"notes":"..."}
  find must occur exactly once; to create a file use "find":"" and the whole content in "replace";
  at most 3 edits, each under 40 lines. No prose, no markdown."""''')

s = s.replace('''ACT_SYS = """You are the EXECUTOR. Apply the planner's directives to the repository context.
Reply with ONE JSON object and nothing else:
{"edits":[{"path":"relative/path.py","find":"EXACT existing text","replace":"new text"}],"notes":"..."}
Rules:
- find must be an exact substring that occurs exactly once in that file;
- to create a new file, use "find": "" and put the whole content in "replace";
- keep edits minimal; do not rewrite whole files; no prose, no markdown."""''', '')

# compact plan schema + larger caps
s = s.replace('''Reply with ONE JSON object and nothing else:
{"phases":[{"id":1,"goal":"...","files":["relative/path.py"],"depends_on":[]}],
 "invariants":["..."],"risks":["..."]}
Use only files listed by the user. At least 3 phases. No prose, no markdown."""''',
'''Reply with ONE compact JSON object and nothing else:
{"phases":[{"id":1,"goal":"<=10 words","files":["relative/path.py"],"depends_on":[]}],
 "invariants":["one short line"]}
Use only files listed by the user. Exactly 3 or 4 phases. No prose, no markdown."""''')

s = s.replace("def run(ws: Path, task: dict, log: Path, max_phases: int | None = None,\n        gate=None, n_plan: int = 1600, n_act: int = 2200) -> dict:",
              "def run(ws: Path, task: dict, log: Path, max_phases: int | None = None,\n        gate=None, n_plan: int = 2400, n_act: int = 3500) -> dict:")

# survey call: same system prompt, explicit SURVEY marker in the user message
s = s.replace('''            r1 = chat(EXEC_PORT, [{"role": "system", "content": SURVEY_SYS},
                                  {"role": "user", "content": base + "\\nWhat do you need to know?"}],
                      n_plan)''',
'''            r1 = chat(EXEC_PORT, [{"role": "system", "content": EXECUTOR_SYS},
                                  {"role": "user", "content": base + "\\nSURVEY: what do you need to know? JSON:"}],
                      n_plan)''')

s = s.replace('''            r3 = chat(EXEC_PORT, [{"role": "system", "content": ACT_SYS},
                                  {"role": "user", "content": base + f"\\nPLANNER DIRECTIVES:\\n{dirs_txt}\\n\\nJSON:"}],
                      n_act)''',
'''            r3 = chat(EXEC_PORT, [{"role": "system", "content": EXECUTOR_SYS},
                                  {"role": "user", "content": base + f"\\nDIRECTIVES:\\n{dirs_txt}\\n\\nJSON:"}],
                      n_act)''')

p.write_text(s, encoding="utf-8")
print("unified executor system prompt; caps 2400/3500; compact plan")
