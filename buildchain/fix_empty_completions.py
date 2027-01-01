from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_twoagent.py")
s = p.read_text(encoding="utf-8")

old = '''def chat(port: int, messages: list[dict], n_predict: int, timeout: int = 3600) -> dict:
    body = {"messages": messages, "n_predict": n_predict, "temperature": 0.0,
            "top_k": 1, "stream": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read().decode())
    txt = (d.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    return {"content": txt, "timings": d.get("timings", {})}'''

new = '''def chat(port: int, messages: list[dict], n_predict: int, timeout: int = 3600) -> dict:
    """Raw /completion with a '{' prefill.

    The chat template applied to a user turn that starts mid-file makes this
    model emit EOS immediately (measured: empty content in v4/v5). Feeding the
    same text through /completion, with the constant system text first and a
    literal '{' prefill, keeps the prefix stable for the cache and forces the
    JSON continuation.
    """
    system = messages[0]["content"] if messages and messages[0].get("role") == "system" else ""
    user = messages[-1]["content"] if messages else ""
    prompt = (system.strip() + "\\n\\n" + user.strip() + "\\n\\n{").strip()
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
            "top_k": 1, "stream": False, "cache_prompt": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read().decode())
    txt = d.get("content") or ""
    return {"content": "{" + txt, "timings": d.get("timings", {})}'''

assert old in s
s = s.replace(old, new)

# a short prose preamble before the repo text so the user turn opens as prose
s = s.replace('''            base = f"{prefix}\\n\\nTASK:\\n{spec}\\n\\nPHASE {ph.get('id')}: {ph.get('goal')}\\n"''',
'''            base = (f"You are working in a Python repository. The context below is the current source.\\n"
                    f"{prefix}\\n\\nTASK:\\n{spec}\\n\\nPHASE {ph.get('id')}: {ph.get('goal')}\\n")''')

s = s.replace('''        msg = (f"{prefix}\\n\\nTASK:\\n{spec}\\n\\n"''',
'''        msg = (f"You are working in a Python repository. The context below is the current source.\\n"
               f"{prefix}\\n\\nTASK:\\n{spec}\\n\\n"''')

p.write_text(s, encoding="utf-8")
print("switched to /completion with '{' prefill and a prose preamble")
