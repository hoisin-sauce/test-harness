from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\docs\plans\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s = s.replace(
    """| arm | decode tok/s |
|---|---:|
| executor alone, depth 5 | 128.1 |

(remaining arms recorded as they land.)""",
    """| arm | decode tok/s | vs alone |
|---|---:|---:|
| executor alone, depth 5 | 128.1 | - |
| executor + 9B planner resident (ngl 99) | **59.6** | **-53 %** |

**Co-residency costs 2.15x decode.** This is the controlled version of the
in-harness observation (45.6 tok/s under the same two-model shape), and it means
every second the 9B sits on the GPU is paid by the executor. The planner is only
needed for ~2 calls of ~270 tokens per phase, so the fix is either to cap its
GPU layers or not to load it at all (`HARNESS_PLANNER=self`, one Qwen4 copy with
`-np 2`).""")
p.write_text(s, encoding="utf-8")
print("recorded co-residency penalty: 128.1 -> 59.6 tok/s")
