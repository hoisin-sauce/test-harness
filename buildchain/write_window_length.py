from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\RESULTS.md")
s = p.read_text(encoding="utf-8")

start = s.index("Window sweep at 98,848 tokens")
end = s.index("### Clean-build validation (diagnostics stripped)")
new = '''### Window vs length and task: the band was task-specific (2026-12-12, corrected)

Same binary, same tolerance scoring, 2 reps per arm, needles planted at fixed
depths. Two lengths and two task widths:

| length | task | dense | QSA W=0 | QSA W=512 | QSA W=1024 | QSA W=1536 | QSA W=2048 |
|---:|---|---|---|---|---|---|---|
| 16,085 | 6 facts | 6/6 | 6/6 | - | 6/6 | - | - |
| 44,059 | 6 facts | 6/6 | 6/6 | - | 6/6 | - | - |
| **70,159** | **8 facts** | **8/8, 8/8** | **8/8, 8/8** | **8/8, 8/8** | **8/8, 8/8** | **8/8, 8/8** | **8/8, 8/8** |
| 98,848 | 6 facts | 6/6 | 0/6, 0/6 | 0/6, 0/6 | 6/6, 6/6 | 6/6 | 0/6, 0/6 |
| **98,893** | **8 facts** | **0/8, 0/8** | **0/8, 0/8** | - | **0/8, 0/8** | - | - |
| 100,188 | repo QA | 3/3, 3/3 | - | - | 3/3, 3/3 | - | - |

Three corrections follow from this table:

1. **The window is not needed at 70K at all.** Every value — including W=0, no
   window — scores 8/8, twice. The visible-set "band" measured at 99K does not
   exist at 70K.
2. **The 99K failures are mostly the model, not QSA.** On the 8-fact task at
   98,893 tokens the *dense* arm also scores 0/8, twice, with the same
   document-continuation output. QSA cannot be blamed for a task the baseline
   fails.
3. **The one real QSA-vs-dense gap is the 6-fact task at 99K:** dense 6/6 while
   QSA W=0 is 0/6, and W in 640…1536 restores 6/6. That is where the window
   earns its place — a near-limit safety net, not a general requirement.

So the operating rule is length-relative, not a fixed constant:

```
W = (n_kv >= 80,000 cells) ? 1024 : 0
```

- **≤ 70K: W = 0.** Measured 8/8 with no window, so there is no reason to pay
  the +1024 gathered rows.
- **≥ 99K: W = 1024.** Restores dense parity on the task where dense works, and
  avoids the W=2048 failure at that length.
- The 70K→99K crossover is *not* measured (80,000 is the midpoint of 70,159-good
  and 98,893-fragile), and W=1024 at 70K also passes, so a fixed 1024 is a safe
  but slightly wasteful fallback if the length is unknown.
- The old "band is 2,533–3,284 visible cells" claim is withdrawn: the same
  2,050 cells pass at 70K and fail at 99K on the 6-fact task, so neither cell
  count nor context fraction explains the outcome; the pass/fail boundary moves
  with both length and task.

'''
p.write_text(s[:start] + new + s[end:], encoding="utf-8")
print("length-aware window section written")
