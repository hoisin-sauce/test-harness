from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += '''

## Two-agent run: what worked and what the harness still gets wrong (2026-12-13)

First model-driven runs on LS3 (`--planner model --protocol two-agent`):

| stage | prompt_n | predicted_n | outcome |
|---|---:|---:|---|
| planner plan-phases | 202 | 900 (cap) | JSON plan started correctly, **truncated** -> validator saw 0 phases |
| executor survey | 6,951 | 1,200 | prefix processed in full (first call) |
| planner directives | 182 | 1,200 | empty (no unknowns to answer) |
| executor act | 258 | 8,000 (cap) | emitted **prose + raw file text**, not JSON -> nothing applied |
| executor survey 2/3 | 250 / 253 | 1,200 | **prefix cached: 6,951 -> 250 processed tokens** |

So the architecture works exactly as intended on the cache axis: the executor
pays for the repo once (6,951 tokens) and every later call processes only the
~250-token suffix, while the planner's prompts stay ~200 tokens. The failures
are output-contract failures:

1. the plan JSON needs ~1,600 tokens, not 900, so it was cut off;
2. the executor ignores the "JSON only" contract at `/completion` and dumps the
   file text (it echoed the instruction back), so the patch was unparsable;
3. full-file patches are a poor contract for a slow model — one 500-line file
   exceeds the budget and truncation is fatal.

Harness fixes queued from this evidence:

- plan cap 1,600 and a JSON-only retry with the truncated fragment echoed back;
- executor calls through `/v1/chat/completions` (template applies, instruction
  following is stronger than raw `/completion`);
- patch contract as `{"edits":[{"path","find","replace"}]}` instead of whole
  files, so a phase costs hundreds of tokens rather than thousands;
- keep the syntax guard (reject a patch that does not compile) and the
  per-phase gate.
'''
p.write_text(s, encoding="utf-8")
print("two-agent findings recorded")
