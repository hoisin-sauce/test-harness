from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

anchor = "So the operating rule is length-relative, not a fixed constant:"
i = s.index(anchor)
add = '''**Reproduction failure (same day, after the diagnostics were stripped):** the
6-fact / 99K case that passed 6/6 twice at W=1024 later returned **0/6 with the
same setting** on the cleaned build (degenerate `</user>` repetition), while the
auto rule correctly selected W=1024 (`QSA_LOCAL auto: n_kv=131072 -> 1024`).
So the 99K needle outcome is **not reproducible across builds** and the window
is not a reliable stabiliser at that length; it can help, but it cannot be
claimed as a fix. What remains solid is the comparison where the baseline
itself works: at 70K every window (including none) matches dense 8/8, and the
repo-QA task at 100K matches dense 3/3 with and without the window.

'''
s = s[:i] + add + s[i:]

p.write_text(s, encoding="utf-8")
print("reproduction failure recorded")
