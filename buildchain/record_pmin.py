from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s += """

## Confidence gating (--spec-draft-p-min) is a net loss on this workload

3 reps, depth 8, 7K prompt, 512-token generations:

| p_min | decode tok/s | sd |
|---:|---:|---:|
| 0.0 | **130.5** | 0.67 |
| 0.5 | 125.9 | 0.28 |
| 0.8 | 120.8 | 10.37 |

Stopping the draft early when the head is unsure costs more than the verifies it
saves: the tokens it refuses to draft are mostly accepted anyway, and each lost
token costs a full step. So the adaptive switch is **rejected** as a global
setting.

It may still be right for the low-acceptance turns specifically - the planner
JSON runs at acceptance 0.305 and mean len 3.44 - which is why the per-request
field matters: `speculative.p_min` and `speculative.n_max` can be set per call,
so acts keep p_min 0 and JSON turns can use a shallow draft without touching the
global setting.
"""
p.write_text(s, encoding="utf-8")
print("recorded p_min rejection")
