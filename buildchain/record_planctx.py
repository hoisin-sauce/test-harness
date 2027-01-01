from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## ls1-v4: the manifest reached the executor but not the planner

`ls1-selfplan-v4` failed, and its plan was byte-identical to v2's, including
"Update arxiv.py, openalex.py, zenodo.py to register themselves". Cause: I put
the manifest only in the per-phase executor prompt. The **planner** writes the
phase list, and its prompt (`PLAN_PHASES_SYS` + TASK + FILES) still had no
inventory. The manifest is now in both, verified by running `run()` against a
stubbed server:

    planner has manifest: True
    executor has manifest: True
    planner chars: 2742

## The gate hint now carries the traceback location, and it found the bug

v4's real failure was a collection error in every phase, which the old hint
reduced to one line ("1 error in 0.68s"). The gate now keeps traceback frames
and re-runs as:

    ___________________ ERROR collecting tests/test_artifact.py ___________________
    whack26/research/pipeline.py:17: in <module>
    whack26/research/arxiv.py:78: in <module>
    whack26/research/registry.py:37: in register_source
    E   ValueError: research source already registered: 'arxiv'

That is the whole defect in four lines: importing `pipeline` imports `arxiv`,
which calls `register_source` for a name the registry has already registered.
v4 never got that information; it applied 16 and 23 edits in phases 2 and 3 and
the same ValueError survived to the end.

Two related fixes:

- the repair hint keeps 24 lines (was 6) and includes `file.py:NN:` frames;
- `current_impl(ResearchCache.invalidate)` is only appended when the hint
  mentions `invalidate`, instead of being injected into every task's repair
  prompt (it was ls3-specific and pure noise for ls1).
"""
p.write_text(s, encoding="utf-8")
print("recorded the planner-manifest gap and the traceback hint")
