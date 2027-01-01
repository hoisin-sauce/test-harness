# Oracle-Free Invariant-Constructor Methodology

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart),
> `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use
> `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a
> subsystem/research/evidence note, not the canonical onboarding or operating rules.

Purpose: keep the invariant-test constructor genuinely oracle-free when it is
evaluated against held-out gold white-box fixtures (G1–G14).

## Core separation

- **Allowed runtime inputs** for test construction: the invariant statement,
  `target`, `covers`, and any API card/source that the configured mode is
  explicitly allowed to read. In **plain/source-blind** mode the gold source,
  gold tests, gold mutants, and gold-derived conventions are NOT allowed.
- **Grading-only inputs**: held-out gold source, hand-written gold tests, gold
  mutants, gold survivor lists, and per-fixture scores. These may be used to
  evaluate a completed arm, never to design or edit prompt rules.
- **A generated test suite must be derived from the invariant text plus
  generic software-testing principles.** If a fixture can only be solved by
  encoding details from its gold source/tests/mutants, that is evidence of an
  under-specified invariant, not permission to add a hidden rule.

## Prohibited tailoring (examples of what slipped in before)

Do not put fixture-specific conventions, constants, signatures, masks,
ordering choices, schema fields, or examples into generic prompts, caveats,
or obligation cards. Previously admitted contaminants included:

- exact redaction mask or `SECRET_KEYS` values (e.g. `api_key/token/password`)
- exact HTTP retry signature/parameter names/default backoff/status set
- exact `SOURCE_RANK` field schema, dedupe sort key, merge separator, author
  ordering, identifier-normalization rule
- exact `append` return value / seq-return convention
- exact clock signature (`put(key, value)` vs explicit `now` parameter)
- exact public state attribute shape (e.g. `rows = []` list of dicts)
- fixture-derived examples in prompts (`prefix None`, `cursor=0`, `limit=5`,
  `ttl=60`, `refresh=True`, `sk-...`, `5xx = 500/502/503`, etc.)

Allowed generic content is limited to things like:

- "use exact module/class/function/parameter names named by
  invariant/target/covers"
- "preserve parameter order/defaults stated by the invariant"
- "use the standard library only; do not import third-party/network libraries"
- "assert only behavior required by the invariant/target/covers"
- "prefer relational/dynamically-derived assertions for constants explicitly
  named by the invariant"
- generic test-design advice (positive/negative/boundary/idempotence/copy
  isolation/sequence state checks) with neutral placeholders, not fixture
  vocabulary.

## Iteration protocol (single-fixture first, but clean)

1. Iterate on **one fixture** at a time via `CAP_ALLFIX_ONLY=<id>` for faster
   plumbing/validation feedback.
2. A fixture failure may motivate a change only if the change is a **generic
   algorithm/plumbing fix** (syntax parse, AST validation, repair loop, prompt
   structure, output persistence). It must not encode a domain rule observed
   from that fixture's gold implementation.
3. Every methodology/prompt change must record a **generic rationale** in
   `docs/adaptive_plan_probe/METHODOLOGY_LEDGER.md`; entries such as "added X because G4 needs it" are
   invalid.
4. Before any arm is reported as capability evidence, run the hygiene test
   (`tools/test_oracle_free_hygiene.py`) and label all prior contaminated
   results as non-evidence.
5. Expansion: after clean single-fixture behavior is validated (validation +
   grading), expand to a batch; then run a clean full 14-fixture sweep without
   changing prompt semantics between the clean single and full runs.
6. Ideally validate the generic constructor on a fresh fixture/task not used
   while designing prompts; held-out G1–G14 scores are reported clean only if
   no fixture-derived rule was added during development.

## Pre-flight gate (mandatory)

Run before submitting any blind/evaluation arm:

```powershell
Z:\ivy-harness\research\.venv314\Scripts\python.exe -X utf8 -m pytest \
  tools/test_oracle_free_hygiene.py tools/test_no_gold_leakage.py -q
```

`test_oracle_free_hygiene.py` statically scans the string constants of all
blind prompt/obligation builders for held-out fixture vocabulary and literals
and checks neutral blind prompts for the same. If it fails, fix the prompt
back to generic wording; do not suppress or loosen the test.

## Reporting rules

- Report `enforced` and `strict` separately for clean arms only.
- A score produced before a contamination cleanup is marked
  `contaminated (not capability evidence)`.
- Under-specified invariants/contradictions are reported as benchmark
  limitations; they are not patched by hidden prompt conventions.
