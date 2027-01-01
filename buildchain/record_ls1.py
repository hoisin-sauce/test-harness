from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## ls1 failed because the plan was written blind to 10 of 13 adapters

`ls1-selfplan-v2-d5`: ok False, hidden `test_all_adapters_registered_with_right_kind`.
All four phase gates exit 1. The model's own plan gave it away:

    phase 3: "Update arxiv.py, openalex.py, zenodo.py to register themselves"

There are **13 adapters** in `whack26/research/`, but `required_files` lists three
of them, and only packed files reach the model. It therefore planned to register
three adapters and the hidden test wants all thirteen.

That is a harness defect, not model capability: the executor cannot reason about
files it has never been told exist. Fix: the prompt now carries a grouped module
manifest (names only, ~410 tokens):

    MODULES IN THE REPOSITORY (names only):
      whack26/: __init__.py, __main__.py, artifact.py, ...
      whack26/critic/: __init__.py, checks.py, corpus.py, ...
      whack26/research/: arxiv.py, base.py, cache.py, catalog.py, datacite.py, ...

`whack26/research/` now shows all 22 modules, so a plan can name every adapter
without packing 10 more files (which would overflow the 20,480-token slot).

ls1 also planned 4 phases while the run used `--max-phases 3`, so the final
"pipeline returns the registry" phase never executed. `ls1-selfplan-v3` runs the
full 4 phases with the manifest.
"""
p.write_text(s, encoding="utf-8")
print("recorded the ls1 diagnosis and manifest fix")
