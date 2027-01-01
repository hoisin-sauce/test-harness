from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## Standard mutation library: mutmut 3.10 is now the engine

PyPI is reachable from the gate interpreter, so `mutmut==3.10.0` was installed
into a copy of the gate venv (`buildchain/mutmut-venv`; the whack-26 venv is not
touched). Three things had to be worked out:

1. **Run the console script, not `python -m mutmut`.** With `-m`, mutmut's
   Windows spawn worker dies with `AttributeError: Can't get attribute
   '_init_mutant_generation_worker' on <module '__main__'>`. `mutmut.exe run` works.
2. **`mutate_only_covered_lines=true` reports "no test case for any mutant"** in
   a copied workspace (path/coverage mismatch), so coverage selection stays in
   our layer.
3. **mutmut has no notion of changed lines.** Whole-file mutation of `cache.py`
   produced 255 mutants and took **445 s** against the 3 visible tests
   (~1.7 s per mutant). The per-mutant cost is fine; the whole-file scope is not.

### Two-phase driver (`mutation_check_mutmut`)

- phase 1: start `mutmut.exe run --max-children 1`, watch `mutants/**/*.meta`,
  stop the tree as soon as `source_span_by_key` is written;
- filter keys: span intersects the changed lines (diff against the pre-run
  snapshot) AND a target test covers the line (our per-test coverage map);
- phase 2: `mutmut.exe run --max-children 1 <names...>` for at most 10 keys;
  read `exit_code_by_key` (0 = survived, non-zero = killed).

Measured on the v24 workspace, cap 5: **31 s**, 5 mutants, 3 killed, 2 survived
(mutations in `ResearchCache.__init__`), six uncovered changed lines. Those
survivors are mutations the built-in mutator did not even generate, which is the
concrete gain from the library's libcst operators.

HARNESS_MUTMUT=1 (default) uses mutmut and falls back to the built-in mutator if
mutmut is absent or skipped.

### Bugs the first live runs exposed (v25/v26 failed on them)

- `apply_edits` validated edits to existing files but **not new files**; the
  model wrote `tests/test_agent_phase2.py` containing `def test_...(tmp_path):`
  and it went straight to disk, breaking the final gate with a collection error.
  New files now go through the same compile/duplicate/doc checks.
- an agent test that does not pass is now **deleted** (`discarded: true`) rather
  than left in `tests/`.
- scratch copies use `tempfile.mkdtemp` so a leftover directory cannot cause
  `WinError 183`, and subprocess output is decoded with utf-8/errors=replace
  (mutmut prints unicode progress glyphs).
"""
p.write_text(s, encoding="utf-8")
print("recorded mutmut integration")
