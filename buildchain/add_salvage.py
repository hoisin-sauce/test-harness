from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_twoagent.py")
s = p.read_text(encoding="utf-8")

salvage = '''

def salvage_edits(text: str) -> list[dict]:
    """Recover complete edits from a truncated JSON response.

    The model emits whole method bodies inside "find"/"replace", so the JSON is
    often cut off at the token cap. Each edit object is complete before the
    truncation point, so decode the string fields individually.
    """
    out = []
    for m in re.finditer(r'"path"\\s*:\\s*("(?:[^"\\\\]|\\\\.)*")', text):
        start = m.end()
        nxt = re.search(r'"path"\\s*:', text[start:])
        end = start + (nxt.start() if nxt else len(text) - start)
        seg = text[start:end]
        fm = re.search(r'"find"\\s*:\\s*("(?:[^"\\\\]|\\\\.)*")', seg)
        rm = re.search(r'"replace"\\s*:\\s*("(?:[^"\\\\]|\\\\.)*")', seg)
        if not fm or not rm:
            continue
        try:
            path = json.loads(m.group(1))
            find = json.loads(fm.group(1))
            repl = json.loads(rm.group(1))
        except Exception:
            continue
        out.append({"path": path, "find": find, "replace": repl})
    return out
'''
if "def salvage_edits" not in s:
    s = s.replace("\ndef _safe(ws: Path, rel: str)", salvage + "\ndef _safe(ws: Path, rel: str)", 1)

# use salvage when the JSON is truncated, and raise the act cap
s = s.replace('''            patch = json_obj(r3.get("content") or "") or {}
            if not (patch.get("edits") or []):''',
'''            raw3 = r3.get("content") or ""
            patch = json_obj(raw3) or {}
            if not (patch.get("edits") or []):
                salv = salvage_edits(raw3)
                if salv:
                    patch = {"edits": salv}
            if not (patch.get("edits") or []):''')

s = s.replace('''                patch = json_obj(r3b.get("content") or "") or patch''',
'''                patch = json_obj(r3b.get("content") or "") or patch
                if not (patch.get("edits") or []):
                    patch = {"edits": salvage_edits(r3b.get("content") or "")}''')

s = s.replace("gate=None, n_plan: int = 2400, n_act: int = 3500) -> dict:",
              "gate=None, n_plan: int = 2400, n_act: int = 6000) -> dict:")
s = s.replace("def repair_once(ws: Path, task: dict, log: Path, hint: str, gate=None, n_act: int = 3500) -> dict:",
              "def repair_once(ws: Path, task: dict, log: Path, hint: str, gate=None, n_act: int = 6000) -> dict:")

p.write_text(s, encoding="utf-8")
print("salvage parser added; act cap 6000")
