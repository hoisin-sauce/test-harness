from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\docs\plans\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s += """

## Per-request draft depth: verified live (four independent checks)

Probe on the patched bundle, one prompt, identical model and settings:

| request | accepted length | decode tok/s |
|---|---:|---:|
| `speculative.n_max = 3` | **3.92** | 110.3 |
| `speculative.n_max = 8` | **8.50** | 127.2 |
| absent (server default 8) | **8.50** | 122.6 |
| `speculative.n_max = -1` | rejected, **HTTP 400** | - |

- the value changes the accepted length exactly as asked (3.92 means 3 drafts
  plus the sampled token);
- absent matches explicit 8 to the decimal, so nothing leaks between requests;
- the 400 on -1 proves the field is registered and its hard limit enforced - the
  check that would have caught both earlier mistakes, where an unknown key is
  simply ignored;
- the rate difference (110 vs 127) is a consequence of the shorter accepted
  length, not overhead.

Wiring in the harness (`HARNESS_JSON_DRAFT_N=3`), confirmed by stubbing the
server and reading the request bodies:

    plan-phases  n_max=3   n_predict=2000
    plan-phases  n_max=3   n_predict=2000   (retry)
    survey       n_max=3   n_predict=400
    phase-plan   n_max=3   n_predict=1400
    act          n_max=-   n_predict=2500   (server default 8)
    repair       n_max=-   n_predict=2500

JSON turns accept ~3.4 tokens per step at depth 8, so a depth-3 draft there
wastes less verification; edit turns keep the full depth where acceptance is
0.85-0.98.
"""
p.write_text(s, encoding="utf-8")
print("recorded the per-request depth verification")
