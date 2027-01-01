from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## ls1: where the harness stops being the limiting factor

v8 reached the target file and made the right edit, then failed on the design:

    raise ValueError(f"duplicate source name: {name!r}")
    E   ValueError: duplicate source name: 'dataverse'

The model has now produced both halves of the same design and oscillated between
them across runs:

| run | registry failure |
|---|---|
| v4 | `already registered: 'arxiv'` (central table + per-adapter decorator) |
| v5 | fixed that, then `source_catalog()` recursed into itself |
| v6 | 777 / 778 tests pass |
| v7 | dataverse never registered (file unreachable) |
| v8 | dataverse registered twice |

Every *harness* obstruction on the way is gone: the model can see the inventory,
page an unlisted file, get the live source around the failing line, and be
pointed at the file an assertion implies. What remains is choosing one
registration strategy and sticking to it, which this 35B at Q2 does not do on
its own within 4 phases.

That is the honest boundary: the harness is no longer what fails, so ls1 is
parked and the generalisation evidence moves to ls2 (3 files, 3 phases), which
is the same scale as the task that passes.
"""
p.write_text(s, encoding="utf-8")
print("recorded the ls1 boundary")
