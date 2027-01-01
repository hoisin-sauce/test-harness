from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_twoagent.py")
s = p.read_text(encoding="utf-8")

helper = '''

def current_impl(ws: Path, rel: str, name: str, max_lines: int = 40) -> str:
    """Return the current source of a named function/method, for repair hints."""
    p = ws / rel
    if not p.exists():
        return ""
    txt = p.read_text(encoding="utf-8", errors="replace")
    m = re.search(rf"^(\\s*)def {re.escape(name)}\\(.*", txt, flags=re.M)
    if not m:
        return ""
    start = m.start()
    indent = len(m.group(1))
    lines = txt[start:].splitlines()
    out = [lines[0]]
    for ln in lines[1:]:
        if ln.strip() and (len(ln) - len(ln.lstrip())) <= indent:
            break
        out.append(ln)
        if len(out) >= max_lines:
            break
    return "\\n".join(out)
'''
if "def current_impl" not in s:
    s = s.replace("\ndef _safe(ws: Path, rel: str)", helper + "\ndef _safe(ws: Path, rel: str)", 1)

# include the assertion + the current invalidate implementation in the repair hint
old = '''                hint = "\\n".join((g.get("tail") or [])[-6:]) or g.get("last") or "tests failed"'''
new = '''                hint = "\\n".join((g.get("tail") or [])[-6:]) or g.get("last") or "tests failed"
                impl = current_impl(ws, "whack26/research/cache.py", "invalidate")
                if impl:
                    hint += ("\\n\\nCURRENT IMPLEMENTATION of ResearchCache.invalidate:\\n" + impl +
                             "\\n\\nIf this does not satisfy the failing assertion above, replace it.")'''
assert old in s
s = s.replace(old, new)

p.write_text(s, encoding="utf-8")
print("repair hint now carries the assertion + current invalidate implementation")
