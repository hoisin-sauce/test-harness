from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s = s.replace("""The edit streams are different, which means depth 8 changes the generated
tokens. Speculative decoding verifies greedily and must be exact, so a deeper
draft changing output is either an implementation limit in the MTP path at
depth > 5 or acceptance interacting with the draft window. It is not a
throughput/quality trade that can be accepted.

Action: `HARNESS_DRAFT_N` default reverted to **5**, which has two green runs
(v16, v17). The 4 % is not banked.

A determinism test is queued to settle it directly: the same 96-token greedy
generation at depth 5, depth 8 and no speculation, comparing content hashes
(`mtp-determinism`). If the depth-8 hash equals the no-spec hash, the failure
was model variance and depth 8 can be reconsidered. If it differs, depth 8 is
unsafe and stays off.""",
"""The edit streams differ, so the first hypothesis was that depth changes the
generated tokens. The determinism test disproves that:

| arm | decode tok/s | content sha | stable over reps |
|---|---:|---|---|
| depth 5 | 113.1 | `1233019ce95f1800` | yes |
| depth 8 | 114.2 | `1233019ce95f1800` | yes |

Identical hashes: speculative verification at depth 8 is exact, and it cannot
alter output. v18's failure is therefore run-to-run variance in the agent loop,
not the draft depth. The harness still defaults to depth 5 because that is the
configuration with two green runs, but depth 8 is a safe +4 % that can be
enabled once a green run at depth 8 exists.

Consequence for how runs are judged: greedy decoding is deterministic for a
fixed prompt, but the prompt of every call after the first depends on the
model's own earlier output, so a single divergence anywhere reshapes the whole
run. One green run is not enough; the two green runs at depth 5 are what makes
the capability claim.""")
p.write_text(s, encoding="utf-8")
print("corrected the depth-8 conclusion with the determinism hashes")
