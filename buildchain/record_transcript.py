from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## Tool requests are now a transcript, not an append

`chat_with_reads` used to tack the fetched files onto the end of the same user
message and re-send. The model therefore saw its own request vanish, and a second
round could not tell what it had already asked for. The prompt is now built as a
running transcript:

    [system + base + DIRECTIVES + "{"]
    [assistant turn:   {"docs": ["whack26/research/cache.py"]}]
    [user turn:        TOOL RESULT: <API INDEX ...>]
    ["Reply with the JSON edits object now: {"]

Three tools share the mechanism:

| request | returns |
|---|---|
| `{"read": ["path.py"]}` | whole file, up to 3 x 5,000 chars |
| `{"docs": ["path.py"]}` | API index for that file (signatures + docstrings, ~500 tokens) |
| `{"grep": "pattern"}` | up to 24 `file:line` matches |

The important property is that everything up to the assistant turn is
**byte-identical** to the first prompt, so the cached prefix still hits and only
the assistant turn and the tool output are new tokens. Verified with a stubbed
server:

    rounds: 2
    prefix preserved: True
    assistant turn in prompt2: True
    TOOL RESULT present: True
    docs content present: True
    closing prefill: True
    final content: {"edits":[]}

Also fixed while here: `chat_with_reads` now forwards `draft_n`, which it had been
dropping, so a tool round no longer silently resets a request's draft depth.
"""
p.write_text(s, encoding="utf-8")
print("recorded transcript tool protocol")
