from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += '''

## First successful model-driven long-scope run (2026-12-13)

`longscope_task.py --task ls3 --mode agent --planner model --protocol two-agent`
(planner = Qwen3.5-9B, executor = Qwen4-35B-A3B, cached repo prefix):

| stage | prompt_n | predicted_n | result |
|---|---:|---:|---|
| planner plan-phases | 215 | 2,061 | **plan parsed**, 3 phases, `plan_valid: true` |
| phase1 survey | 7,129 | 410 | prefix paid once |
| phase1 act | 337 | 3,500 | no edits emitted |
| phase2 survey | 183 | 372 | **cached** |
| phase2 act | 179 | 1,392 | **2 edits applied**, gate **exit 0** (83 passed) |
| phase3 survey | 182 | 304 | cached |
| final visible suite | — | — | **exit 0, 1,412 passed** |
| final hidden invariants | — | — | **1 failed** (`schema_bump_misses_old_entries`) |

What this proves:

- the planner (small context) can own the phase split and produce a **valid**
  plan from a ~215-token prompt;
- the executor's repo prefix is paid once (7,129) and every later call costs
  ~180–340 tokens — a ~40x reduction, with the planner at ~200 tokens;
- the executor→planner "unknowns" loop produced real, useful questions
  ("Should an expired row be DELETEd or ignored, and what about offline mode?",
  "Should `cache_key()` gain a schema parameter or should namespacing live in
  `ResearchCache.get/put`?");
- a phase gate passed and the full existing suite stayed green after model edits.

The one hidden failure is the interesting one: the model followed the planner's
advice (schema parameter on `cache_key`) instead of namespacing inside
`ResearchCache.get/put`, so two `ResearchCache(schema=...)` instances still share
keys. That is precisely the cross-file invariant the task exists to test, and it
is invisible to the model — which is by design.

Harness work this run added: unified executor system prompt (survey and act now
share the rendered prefix, which is what restored the cache), plan cap 2,400
with a compact schema, act cap 3,500, search/replace edit contract with
uniqueness + syntax guards, and JSON retry.
'''
p.write_text(s, encoding="utf-8")
print("successful two-agent run recorded")
