from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## The visible-test prefix fix was inert for two runs (naming bug)

`copy_tests` does not copy a test under its own name:

```python
shutil.copy2(f, ws / "tests" / f"test_ls_{src.name}_{f.name}")
```

so `longscope/ls3/visible/test_ls3_api.py` lands as
`tests/test_ls_visible_test_ls3_api.py`. The code that built
`visible_test_paths` and the `VISIBLE_TESTS` allowlist used the source name, so
the path did not exist and the allowlist never matched. Consequence: v14 and v15
ran with **the visible test absent from the cached prefix** and **the repair hint
unable to quote it** (fail-closed after the hardening).

Evidence: the first prompt of v15 was 7,188 tokens, i.e. unchanged from v14's
7,132, whereas including the visible test measures ~8,027 tokens.

Both now mirror `copy_tests`' naming, verified against the v15 workspace:

    copied names  : ['test_ls_visible_test_ls3_api.py']
    exist in ws   : [('test_ls_visible_test_ls3_api.py', True)]
    old (buggy)   : ['test_ls3_api.py'] -> [False]
    repair hint bytes: 966

v16 is the first run where the executor actually sees the acceptance contract in
its cached prefix.
"""
p.write_text(s, encoding="utf-8")
print("recorded the naming bug and its evidence")
