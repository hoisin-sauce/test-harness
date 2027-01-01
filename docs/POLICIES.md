# Emission & routing policy (design)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** this policy document is design input; any harness
> implementation of it must follow `AGENTS.md` / `docs/CODE_QUALITY.md` (generic core
> code/prompts/comments/defaults, no task-specific heuristics; preserve
> compatibility facades/CLI/env/result contracts; add regression tests for every
> failure; no new broad exception handlers; run `tools/run_cpu_checks.py`,
> purity, ratchet, task lint, and relevant audit/probe/GUI suites; use `gpuq`
> for live GPU/model runs).

Goal: decide, per task, **how many tokens the model may emit** and **how it
should be routed into the skill tree**, from measured outcomes rather than
taste. Two knobs, one scorer, one feedback loop.

## 1. Why this is worth doing (measured)

| Observation | Number |
|---|---|
| Decode cost | 9.7 ms/token @3K |
| Typical JSON edit (35B) | 85 tokens/test → ~0.8 s |
| Verbatim model (9B) | 15,350 vs 7,670 output tokens → **84 % of wall spent decoding** |
| Skill-select emit | ~6 tokens → ~0.06 s |
| Skill body append (cached prefix) | 259-token delta → **1.7 s** |
| Full re-prefill of the same context | 139 s @50K |

So output length is a first-order cost, and prefix-cached appends are cheap.
Both knobs are worth automating.

## 2. Policies (a finite, verifiable set)

| id | shape | max_tokens | stop / grammar | use when |
|---|---|---:|---|---|
| P0 | open prose | 1024 | none | explain / analyse |
| P1 | JSON edit | 320 | balanced `{}`, no prose | patch an existing file |
| P2 | skill-select → act | 512 | `skill: <path>` then action | routing needed, small tree |
| P3 | drill-down (≤2 levels) → act | 512 | `skill: <path>` per level | large tree (>100 nodes) |
| P4 | long-form | 2048 | none | design / plan / migration |

Each policy is a *candidate per task class*, not a global setting.

## 3. Task features (available before generation)

- `class` from the task spec (patch / new-file / refactor / explain / plan)
- target file size in tokens, and number of target files
- whether verifiable tests exist for the target (the strongest signal —
  tests make short bounded output safe)
- prior pass rate for `(class, policy)` from the outcome log
- skill-tree size and the model's previous selection entropy for this class

## 4. Scorer

For each `(class, policy)` keep Beta(α, β) over pass/fail and running means of
tokens and wall. Choose

```
argmax_p  [ P(pass | class, p) − λ · cost(class, p) ]
subject to P(pass) ≥ floor(class)
```

- `cost` uses measured ms/token and expected output length.
- `floor(class)` is the current default policy's pass rate − ε, so the chooser
  cannot silently regress quality.
- Exploration is capped (e.g. 5 % of tasks) and only on classes where the
  floor is already met.

This is a small Thompson-sampling bandit over 5 arms per class; because every
outcome is test-verified, exploration is safe.

## 5. Output limiting, concretely

1. **Hard cap** from the chosen policy.
2. **Grammar / stop**: close the JSON object, or stop on the documented
   terminator, so the model cannot spend 400 tokens on prose.
3. **Truncation handler**: `finish_reason == "length"` → retry once with
   `cap × 1.5` and "be terser". Log it as a policy miss, which raises that
   arm's β and demotes it for the class.
4. **Continuation path**: for legitimate long outputs, a second call with the
   same cached prefix + "continue exactly" — costs only the new tokens.

Break-even intuition: limiting saves `(cap_default − cap) × 9.7 ms` per call;
a truncation costs one retry (~1.5× cap plus prefix, usually cached). With a
miss rate under ~15 % the cap pays for itself.

## 6. Skill-tree routing

Decision is arithmetic, both sides measured:

```
flat catalog:   one-time prefill of N_nodes × ~40 tok
drill-down:     depth × (~0.2 s append) + one short emit per level
```

- ≤ ~100 nodes → **flat catalog in the cached prefix** (≈4K, paid once).
- \> 100 nodes, or leaf bodies > 5K → **drill-down**, depth-limited to 2.
- Ambiguity guard: if the model has mis-selected on this class before, add the
  parent catalog back into the retry prompt (cheap, cached prefix still valid).

Cache hygiene: append-only. Sibling switches (`sql` → `postgres` → `sql`) cost
only the new body *if* `--cache-ram` holds the variants; budget ~1–2 GiB per
active branch at 16–24K.

## 7. Evaluation plan

1. **Offline replay**: run the five policies over the same 20-task slice,
   3 seeds; record pass rate, tokens, wall per `(class, policy)`.
2. **Calibration**: fit the Beta priors from that log; verify the chosen
   policies on a held-out slice.
3. **Online**: deploy with exploration capped at 5 %, floor = best offline
   pass rate − 1 test. Any class that loses a test is reverted to its default
   policy automatically.
4. **Whole-harness gate**: T20 90/90 then T240 494/494 + 1,411 before the
   policy layer is enabled by default.

## 8. What this does *not* fix

- Output length driven by *uncertainty* (the model genuinely doesn't know) —
  capping just truncates a bad answer; the verifier must catch it.
- Cross-file coherence; no policy knob addresses that.
- Long-context decode cost; that is QSA's job.
