from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## Coverage-guided mutation testing (`tools/mutation.py`)

The question was whether the agent's tests are exhaustive, not just whether they
pass. The harness now mutates the lines the agent *changed* and asks whether the
targeted tests notice.

### Only reachable, changed code is mutated

1. `changed_line_numbers(before, after)` diffs the file against the pre-run
   snapshot to get the changed lines;
2. pytest collects the target tests (agent test file + task visible tests);
3. each test is run under `coverage` and the executed `(file, line)` set is
   recorded per test;
4. mutants are generated **only** for changed lines that some test executes;
   changed lines nobody executes are reported separately as `uncovered` - that
   is the real gap (untested new code), not a mutation score.

Each mutant runs only against the tests that covered its line, so the cost scales
with reachability. The run happens in a scratch copy, never the working tree.

### Mutators (AST)

comparison swap (`==`/`!=`, `<`/`<=`, `>`/`>=`, `in`/`not in`, `is`/`is not`),
boolean op swap (`and`/`or`), arithmetic swap (`+`/`-`), bool constant flip,
`return expr` -> `return None`, `not X` -> `X`.

### Result on the v24 workspace (visible test as the only target)

    elapsed 13.9 s
    lines changed 41, covered 13
    mutants 1, killed 1, survived []
    uncovered changed lines: 6  (e.g. whack26/research/cache.py:157, 300, 312)

Three test nodes, one mutant killed, and six changed lines that the visible test
never executes - which is exactly the kind of gap the mutation check is for.
Docstring lines are excluded from `uncovered` via `tokenize` (they are not
executable code).

### Feedback and enforcement

When the gate fails, the repair hint carries:

    MUTATION CHECK:
    your tests never execute changed lines: ...
    mutants your tests did not catch: ...

and once per phase, if a gap was found, the executor gets one bounded
"strengthen the tests" turn naming the surviving mutants and uncovered lines.
That turn is capped at one attempt and re-checks that the tests still pass.

### Cost

One coverage subprocess per target test (~1 s each) plus one pytest run per
mutant, in a scratch copy. Measured: ~14 s for a 3-test target set in ls3. That
is on top of the phase gate, and is the price of knowing the tests have teeth.
"""
p.write_text(s, encoding="utf-8")
print("recorded mutation testing design")
