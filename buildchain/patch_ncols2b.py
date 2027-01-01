from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\llama.cpp-9b2\ggml\src\ggml-cuda\fattn-tile.cuh")
s = p.read_text(encoding="utf-8")
old = "        if (n2dbg < 4) {"
new = "        if (dst->src[0]->ne[1] == 1 && n2dbg < 4) {"
if old not in s:
    print("anchor missing")
    raise SystemExit(2)
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("probe limited to decode calls")
