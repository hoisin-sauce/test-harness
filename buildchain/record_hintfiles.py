from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## A failure hint must name a file the model can anchor on

v7 (paging available) still ended on the same test, and the gate output explains
why the repair turns were blind:

    >       assert "dataverse" in DATASET_SOURCES
    E       AssertionError: assert 'dataverse' in frozenset()
    FAILED tests/test_research_dataverse.py::test_dataverse_source_name_is_registered

`DATASET_SOURCES` is an empty frozenset, i.e. `base.py` derives it from a
registry that is still empty at import time. But the traceback names only the
**test** file, so `current_files()` had nothing to page and the hint carried no
authoritative source text at all (`current_files chars: 0`).

`hint_files()` closes that gap by resolving what the assertion *implies*:

| hint content | resolved file |
|---|---|
| `assert 'dataverse' in frozenset()` | `whack26/research/dataverse.py` |
| `assert "dataverse" in DATASET_SOURCES` | `whack26/research/base.py` (defines the symbol) |
| both lines together | both files, 8,219 chars (~2,054 tokens) |

It scans quoted lowercase identifiers for a matching module name and ALL_CAPS
symbols for their defining file, and the repair hint uses it whenever
`current_files()` finds nothing.

`ls1-selfplan-v8` runs with that resolution. 2,054 extra tokens still fits
beside the 14.1k prefix and a 2,500-token act in a 20,480-token slot.
"""
p.write_text(s, encoding="utf-8")
print("recorded hint_files")
