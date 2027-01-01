from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## Documentation is now checked against the code, not just requested

Three checks run when an edit is applied, before it is accepted:

| check | severity | why |
|---|---|---|
| signature changed but the docstring is byte-identical | **reject** | the documented interface no longer describes the code |
| docstring documents `:param name:` that is not an argument | **reject** | stale parameter docs are actively misleading |
| new public definition with no docstring | warn (fed to the repair turn) | the repo tolerates it, but the model should know |
| the file contains `>>>` and those examples fail | **reject** | the description demonstrably does not apply |

Verified on synthetic sources:

    1 same        : ([], [])
    2 body only   : ([], [])
    3 sig change  : 'f: signature changed (a, b -> a, b, c) but its docstring was not updated'
    4 stale param : 'f: docstring documents :param bb: which is not an argument'
    5 new public  : warning 'g: new public definition has no docstring'
    9 doctest     : 'doctest failed: ... 1 of 1 in d.h ...'

and end to end through `apply_edits`:

    bad doctest       -> rejected, file reverted
    good doctest      -> applied
    body edited so the example no longer matches -> rejected

The API index also annotates `# NO DOCSTRING` on public defs, so the model sees
the gap before it edits rather than after it is rejected.

### A validation bug worth remembering

The first doctest check ran `python -m doctest <path>`. When the corrected file
had the same byte size as the previous one and was written inside the same second,
CPython reused the cached `.pyc` and the *old* version was validated - the check
reported `Expected: 5, Got: 4` for a file that contains `4`. Re-running the same
path twice reproduced it deterministically; a different path did not.

The check now compiles and execs the source itself:

    src = open(sys.argv[1]).read()
    mod = types.ModuleType('doctest_target')
    exec(compile(src, sys.argv[1], 'exec'), mod.__dict__)
    doctest.testmod(mod)

which has no cache to be stale. Any validator that reads code through the import
system has this hole; this one does not.
"""
p.write_text(s, encoding="utf-8")
print("recorded documentation validation")
