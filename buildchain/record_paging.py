from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## The real long-scope ceiling: the executor could only edit packed files

v6 with the stale-anchor fix jumped from 510 to **777 passing** tests (the suite
has ~778), but still failed on one thing, and it is the structural limit:

    FAILED tests/test_research_dataverse.py::test_dataverse_source_name_is_registered
    FAILED (hidden) test_all_adapters_registered_with_right_kind
    grep: only arxiv.py, openalex.py, zenodo.py call register_source

Those are exactly the three adapters in `required_files` and therefore in the
cached prefix. The other ten adapters exist but the model cannot produce a valid
`find` for a file it has never seen, so it can never add the decorator. The
manifest told it the files exist; the protocol gave it no way to read them.

That is a hard ceiling on multi-file work, so the executor now has a read step:

    EXECUTOR_SYS: You may edit a module that is not in the context by first
    replying {"read": ["relative/path.py"]}; the file contents are appended and
    you are asked again. Do this instead of guessing the file's text.

`chat_with_reads()` implements it for the act and repair turns: parse the reply,
and if it carries `read`, append up to 3 whole files (5,000 chars each) and
re-issue the same turn, at most twice. Verified with a stubbed server whose
first reply requests `dataverse.py`:

    prompts sent: 2
    2nd prompt has FILE dataverse: True
    2nd prompt chars: 5145 (~1286 tokens)

Paging beats packing here: 13 adapters at ~5 KB each is ~16k tokens, which would
not fit next to the 13.6k phase prefix in a 20,480-token slot, while one or two
paged files fit comfortably.

`ls1-selfplan-v7` is the run with paging in the act and repair turns.
"""
p.write_text(s, encoding="utf-8")
print("recorded the paging capability")
