from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\docs\plans\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s += """

## Full diagnostic sweep (same night, after the decode attribution)

Three benches, 3 reps each, depth 8, 7K prompt, 512-token generations, 28k-char
corpus. Each arm is interleaved inside its job, so the comparison is within-run.

| job | arms | question |
|---|---|---|
| `diag-engine-sweep` | ub 256 (baseline), ub 128, ub 512, b 4096, KV q4_0 | does the ubatch or KV format matter at depth 8? |
| `diag-runtime-sweep` | mmap (baseline), mlock, mmap+mlock, graph chunk 4096, chunk 4096 + GRAPH_OPT | does host-memory residency or graph chunking matter? |
| `diag-mmq-vs-mmvq` | MMVQ cap 4 (baseline) vs cap 2 (forces MMQ at 4-token batches) | is the fused MMVQ kernel better than MMQ for MoE at 4 tokens? |

Reference from the same bench family: depth 8 = 133.7 +/- 0.5 tok/s, depth 5 =
128.4 +/- 0.4, and the noise floor is sd 0.2-0.8, so only differences above
~2 % count.

Expected outcomes, stated before the data arrives:

- ub 128/512: likely neutral, since decode batches are 1/2/4 tokens;
- b 4096: neutral, batch size does not bind at these token counts;
- KV q4_0: small gain at most (attention measured at 2.2 % of decode), and a
  quality risk, so it would need a win to be considered;
- mlock: possible small gain if the host-resident PLE table is being paged;
- graph chunk 4096: small gain if the 512-node chunking produces 2-3 graphExec
  launches per step;
- MMQ at 4 tokens: unknown, which is why it is being measured.
"""
p.write_text(s, encoding="utf-8")
print("recorded the diagnostic plan")
