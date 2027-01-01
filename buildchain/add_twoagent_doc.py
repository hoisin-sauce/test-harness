from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += '''

## Cached-context two-agent protocol (2026-12-13)

The single-agent loop puts the whole repo in one model's context and asks it to
plan and act. That wastes the fast model and makes the slow model do bookkeeping
it does not need. The two-agent protocol splits the roles:

| role | model | context | job |
|---|---|---|---|
| planner | Qwen3.5-9B (fast) | spec + executor's questions only (small) | own the phase split, answer unknowns with directives |
| executor | Qwen4-35B-A3B | full repo pack as a **byte-identical cached prefix** | survey for unknowns, then emit per-phase patches |

Per phase: `executor.survey(prefix + short suffix)` → `planner(spec + unknowns)`
→ `executor.act(prefix + directives + short suffix)` → tests. The long prefix is
never re-sent as new tokens: llama-server's prefix cache serves it, and the
server's own `prompt_n` proves it.

### Measured cache behaviour (single-agent model run, LS3)

```
stage     prompt_n  predicted_n
plan         7,039         900      <- full repo pack, first call
phase 1        220        2,600     <- prefix cached; only the suffix was processed
```

A 32x reduction in processed prompt tokens on the second call, with no cache
flags beyond the server's default single-slot reuse.

### Why the split helps long scope

- the executor's context is fixed and cached, so per-phase cost is the *suffix*,
  not the repo;
- the planner never needs the repo, so it can be a 9B model and answer in
  seconds;
- the executor's "unknowns" are the only thing that crosses back, which keeps
  the planner's context small and makes the information flow explicit;
- the planner owns the phase split, so the harness no longer supplies it.

### Wiring

```
longscope_task.py --task ls3 --mode agent --planner model --protocol two-agent
```

`--planner scripted --protocol single` remains the model-free path used by the
red/reference validity checks.
'''
p.write_text(s, encoding="utf-8")
print("two-agent architecture documented")
