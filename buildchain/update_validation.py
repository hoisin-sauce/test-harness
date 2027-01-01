from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
i = s.index("## Validation status (measured 2026-12-13)")
new = '''## Validation status (measured 2026-12-13)

| Task | red (pristine) | reference (solved) | evidence |
|---|---|---|---|
| LS1 registry | **FAIL** | **PASS** 1,415 + hidden 1,420 | `results/ls1_red.json`, `ls1_reference.json` |
| LS2 retry policy | **FAIL** | **PASS** 1,413 + hidden 1,417 | `results/ls2_red.json`, `ls2_reference.json` |
| LS3 cache schema | **FAIL** | **PASS** 1,412 + hidden 1,415 | `results/ls3_red.json`, `ls3_reference.json` |

All three tasks are now well-posed: each fails on the pristine tree, and each
reference passes the entire existing suite **and** its hidden cross-file tests.
The references also flushed out real constraints the tasks must respect:

- LS1: the registry kind table must agree with `record_kind()` (`wikipedia` and
  `websearch` are `"web"`, not `"meta"`);
- LS2: the policy backoff must reproduce the existing `BACKOFF_SECONDS`
  (`1.0, 4.0`) or existing retry tests fail, and the websearch override must
  differ in *backoff* rather than attempt count (an existing test pins its
  three attempts);
- LS3: `cache_key()` returns a hash, so prefix invalidation has to match the
  stored `source` column as well as the key prefix.

That is exactly the class of cross-file disagreement the old T20/T240 tasks
cannot detect, which is the point of the harness.

### Planning machinery exercised (`--mode agent`)

| run | result |
|---|---|
| scripted plan for LS1 | `plan_valid: true`, phase gates 1→3 each executed (`exit 1` before implementation), final gates `exit 0`, **overall ok** (`results/ls1_agent.json`) |
| deliberately bad plan | `plan_valid: false`, **9 errors** (too few phases, missing file, 6 uncovered required files, no invariants), no phases executed, overall fail (`results/ls1_agent_badplan.json`) |

So the plan validator rejects under-scoped plans before any edit, and the
per-phase gates run after each phase. The step still not demonstrated is a real
model producing the plan and the per-phase patches; `--mode agent` currently
uses a scripted planner plus the reference as the execution, which validates the
gates but not model planning quality.

'''
p.write_text(s[:i] + new, encoding="utf-8")
print("validation status updated: all 3 tasks + agent mode")
