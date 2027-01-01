from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## Self-inflicted: a NameError killed ls1-v3 in 15 s

Adding `{manifest}` to the phase prompt without defining the variable raised
`NameError` on the first phase of `ls1-selfplan-v3`, 15 s into the run. The
`py_compile` check passes for an undefined name inside a function, so it was
only caught by reading the job traceback.

Guard now used for every edit to `run()`: execute it against a fake server
(`subprocess.Popen` and `urlopen` stubbed) so the whole control flow runs.

    run() completed, phases: 1 calls: 4
    no NameError

`ls1-selfplan-v4` is the rerun. Its survey prompt is ~13.6k tokens versus 13.2k
in v2, i.e. the manifest is actually in the prefix:

    prompt processing, n_tokens = 8192, progress = 0.60  ->  ~13,650 total
"""
p.write_text(s, encoding="utf-8")
print("recorded the NameError and the dry-run guard")
