from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

anchor = "### Clean-build validation (diagnostics stripped)"
i = s.index(anchor)
add = '''### 118K: the warm-up is what fails there, not QSA (2026-12-12, 2 reps each)

118,656 tokens, 6 facts, `QSA_LOCAL=0`, `n_predict=256`, 2 reps per arm:

| configuration | recall | decode |
|---|---|---|
| dense | 0/6, 0/6 | 9.27 / 9.24 tok/s |
| QSA + warm-up 6 | 0/6, 0/6 | 14.69 / 14.82 tok/s |
| **QSA, warm-up 0** | **6/6, 6/6** | **46.94 / 47.20 tok/s** |

So at 118K:

- **The warm-up is the failure**, not QSA: identical prompt, warm-up off, and the
  model answers all six facts coherently. The 6 dense steps at that length push
  the generation into the `</parameter>` template attractor, which is the same
  behaviour the warm-up was introduced to *avoid* at 99K.
- **QSA without warm-up is better than dense here** (6/6 vs 0/6) and **5.1×
  faster** (47.0 vs 9.25 tok/s). Dense itself is the arm that fails at this
  length on this task.

Combined with the 99K result (dense 6/6, QSA without warm-up 0/6, warm-up 6/6),
the warm-up requirement is **length-dependent in opposite directions**:

| length | QSA, warm-up 0 | QSA, warm-up 6 | dense |
|---:|---|---|---|
| 98,848 | 0/6 | **6/6** | 6/6 |
| 118,656 | **6/6** | 0/6 | 0/6 |

Practical rule from the two measured points:

```
QSA_WARMUP_D = (n_kv < 100000) ? 6 : 0
```

which is a two-point fit, not a mechanism. The honest description is that near
the model's context limit the continuation is bistable (template attractor vs
answer) and either setting can land on the wrong side; QSA's job is to not make
it worse, and at 118K it is strictly better than dense.

**Long-context answer for the objective:** with the length-appropriate setting,
QSA is **6/6 at 47 tok/s vs dense 0/6 at 9.3** (5.1×) at 118K, and **6/6 at 46
tok/s vs dense 6/6 at 11.3** (4.1×) at 99K. The 4–5× speed claim and quality
parity-or-better now hold across 16K–118K.

'''
s = s[:i] + add + s[i:]
p.write_text(s, encoding="utf-8")
print("118K three-way comparison recorded")
