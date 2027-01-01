> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel runs. This page is a generated-test weakness/evidence analysis note, not the canonical onboarding or operating rules.

# Generated-Test Weaknesses Report

## Scope and Method

Read-only analysis of the generated-test artifacts from the first completed
cases in `full-suite-highvalue-20261231`:

- `H7_brackets_balanced` (strict pass)
- `H15_parse_version` (strict pass)
- `H10_luhn_valid` (strict pass)
- `H20_parse_cents` (baseline failure)

For each case, inspected generated tests, planner contract/invariant metadata,
baseline/mutation/coverage results, and one-shot turn behavior. The goal was
to assess what was actually generated, whether test quality matches the
strict/mutation scores, and what generic weaknesses remain.

The first three were one-shot successes: one generation attempt, two
parametrized test functions, no continuations, no static recovery, no
audit/semantic/guard calls, 100% line coverage, and full applicable-mutant
kills. They are genuine public-API tests without private/implementation
coupling or held-out leakage. H20 shows a complementary failure case where a
generated negative row invents an unstated domain limit.

The weaknesses below concern coverage breadth, oracle independence, metadata
accuracy, mutation assurance, input-domain invention, and skipped review—not
cheating or invalid passes.

## Per-Case Weaknesses

### H7_brackets_balanced

Generated:
- 30 valid/invalid bracket rows with explicit expected booleans;
- 8 non-string rows asserting `ValueError`;
- pure local stack-based reference helper plus explicit expected table.

Weaknesses:
- **Duplicate row:** `("(", False)` appears twice.
- **Oracle near-duplication:** the local reference helper is structurally
  close to the natural implementation; the explicit expected table provides
  the main independent oracle.
- **Finite fixed examples only:** no randomized/fuzz-style strings or deep
  nesting cases; adequate for this simple contract but not broad property
  assurance.
- **Exact identity assertion:** `assert result is expected` is stricter than
  general equality; contract requires booleans so acceptable here, but less
  flexible if contract allowed compatible truthy values.
- **Skipped review:** audit skipped the suite; small duplicate/advisory issues
  were not reviewed.
- **Advisory hint mismatch:** `return_contract` was flagged advisory-uncovered
  even though the test explicitly checks booleans/identity.

### H15_parse_version

Generated:
- 5 valid rows checking exact tuple equality, tuple type, length, and integer
  values;
- 26 invalid rows asserting `ValueError` across non-str, component count,
  empty components, non-ASCII digits, leading zeros, whitespace, and
  non-digit characters.

Weaknesses:
- **Small valid-input domain:** only five positive examples; larger integers,
  additional valid variants, and wider numeric ranges are not exercised.
- **Partition gaps:** signs (`+1.2.3`, `-1.2.3`), tabs/newlines, and extra
  punctuation are not explicitly isolated.
- **Non-ASCII coverage is partial:** non-ASCII digit tests cover first/middle
  components, not the patch component.
- **Clause-paraphrase risk:** invalid rows closely mirror the explicit
  invariant clauses; this is legitimate for the contract but provides limited
  evidence of generalization beyond the listed examples.
- **Negative checks only assert exception type:** appropriate to the contract,
  but weak in assertion-quality terms; no property/round-trip style checks
  beyond tuple shape.
- **Skipped review:** audit skipped the suite; no independent check for
  additional partition gaps.
- **Fixed examples only:** no randomized/property generation; a lookup/table
  implementation could theoretically satisfy the finite sample.
- **Misnamed row:** `"999.999.999"` is labeled `max_digits` but is not an
  actual boundary value from the spec.

### H10_luhn_valid

Generated:
- 9 invalid-input rows asserting `ValueError` (non-str, empty, malformed,
  punctuation, Unicode digits);
- 20 checksum rows comparing against a test-local `_reference_luhn` helper;
- asserts `isinstance(result, bool)`.

Weaknesses:
- **Incorrect comments/labels:** several inline comments are mathematically
  wrong (e.g. comments claiming certain rows are valid/invalid while the
  reference computation differs); expected values are computed correctly, so
  tests pass, but comments are misleading maintenance evidence.
- **Duplicate row:** `"99"` is repeated.
- **Oracle shared-assumption risk:** `_reference_luhn` duplicates the same
  specified algorithm rather than expressing an independent property or
  metamorphic invariant. A shared spec misreading could pass both.
- **Fixed finite rows:** 29 curated values; no randomized/checksum-property
  or generated coverage beyond selected examples.
- **Invalid mutation definition:** one generator-supplied mutant used a
  non-matching `find` snippet, did not apply, and was excluded; "10/10" means
  10 applicable mutants, not all 11 definitions.
- **Weak negative assertion quality:** invalid test only asserts exception
  class; no exception-message/edge distinction beyond input classes.
- **Skipped review:** audit skipped the suite, so wrong comments and the
  invalid mutation definition went unreviewed.

### H20_parse_cents

Generated:
- `test_parse_cents_valid_returns_dollars_times_100_plus_cents` — 22 valid
  rows checking exact int cents derived from `dollars * 100 + cents` via a
  local helper;
- `test_parse_cents_invalid_inputs_raise_value_error` — a large parametrized
  matrix asserting `ValueError` for non-str, empty/dollar-only, leading zeros,
  commas, signs, whitespace, non-ASCII digits, punctuation/controls and one
  "big_num" row.

Weaknesses:
- **Invented unstated constraint (baseline-breaking):** the invalid test
  marks `"123456789012345678901234567890"` as invalid with id `big_num`, but
  the public contract allows a nonzero ASCII digit followed by zero or more
  ASCII digits with no maximum length. The reference implementation correctly
  parses it to a large integer cents value. The negative row therefore raises
  an `AssertionError`/exception failure, not `ValueError`.
- **One bad row masks an entire validation family:** because every invalid
  class shares one parametrized function, the single bad row fails the whole
  negative test at baseline and excludes it from mutation scoring.
- **Mutation score collapse:** only the valid test contributes; score is
  `0.40` (8/20), with many validation mutants missed (`non-str/empty guard`,
  wrong exception class, leading `$`/sign/frac-digit/whitespace/comma/Unicode
  digit/repeated-zero mutations).
- **Invalid-row density / over-enumeration:** the negative matrix enumerates
  many control characters/punctuation rows without pairing each with a
  distinct stated rule; this bloats the test and increases risk of one
  incorrect row poisoning the entire parameterized test.
- **No audit review:** selective audit chose not to audit (`called: false`,
  `selection_reasons: []`), so the unstated maximum-length assumption was not
  challenged by the semantic/unstated-constraint lens.
- **Flow cost:** one generation attempt with one continuation turn, ~470s
  generation wall and 2,807 predicted tokens before failing at baseline.

## Common Weaknesses Across All Three Successful Cases

1. **Finite example suites, not property-based or fuzz-tested**
   - Coverage/mutation success is measured against a small generated mutant
     set and curated rows. It demonstrates behavior on sampled inputs, not
     arbitrary-domain correctness.
2. **Reference helpers can mirror the same misunderstanding as the contract/spec**
   - Local helpers are useful and independent of the target implementation, but
     when written as a near-translation of the stated algorithm they may share
     conceptual errors with the generator/spec reading.
3. **Metadata/comments can drift from computed test values**
   - Comments and row ids are not validated; H10 has wrong mathematical
     comments; H15 has a misleading boundary label; H7 has a duplicate row.
4. **Generator-supplied mutation sets can include invalid/non-applicable mutants**
   - Mutation scores only cover `valid_mutants`; non-applied snippets inflate
     denominator confusion and mask source-snippet mismatch.
5. **Audit skipping trades recall for speed on low-risk suites**
   - All three were strict and likely fine, but skipped audit means no review
     of duplicate rows, misleading comments, advisory hint coverage, or oracle
     redundancy. This tradeoff needs monitoring when suites skip audit.
6. **Negative tests often assert only exception class**
   - Contract-consistent and avoiding message brittleness, but weak assertion
     quality metrics and limited distinction between distinct rejection rules.
7. **Advisory hint coverage can be noisy or contradictory**
   - H7/H15 report some advisory hints uncovered even when related return/type
     behavior is explicitly asserted.
8. **Simple pure-function bias**
   - These one-shot successes are small pure functions with explicit
     invariants. They do not validate behavior for stateful, ambiguous, or
     multi-step contracts where partition/disjunct/transition gaps are more
     likely.
9. **Invented domain bounds in negative rows (H20 failure)**
   - A generated negative row treated an arbitrarily long digit string as
     invalid even though the public rule specified no length bound. This shows
     negative test generation can over-constrain input domains beyond the
     stated contract.
10. **Parametrized failure amplification**
    - Putting every rejection class into one large parametrized function makes
      one wrong row fail the whole test, excluding all of those validation
      mutants from mutation scoring and obscuring which input classes were
      actually covered.
11. **Selective audit miss on an over-enumerated value parser**
    - H20 had no ordering/state/isolation triggers and skipped audit, allowing
      an invented bound and over-broad punctuation/control matrix to go
      unreviewed.

## Risk Assessment

- **Correctness risk for H7/H15/H10 passes:** low—public-only tests, baseline
  clean, 100% line coverage, full applicable-mutant kills, no leakage.
- **H20 failure risk realized:** invented maximum-length rejection contradicts
  the public zero-or-more-digit rule; one bad row fails the negative matrix and
  collapses mutation score to 0.40.
- **Generalization risk:** medium—finite examples + near-duplicate helpers
  could miss untested domain behavior on larger contracts, while over-broad
  negative matrices can invent unstated bounds.
- **Process risk:** medium—successful one-shot skips audit and recovery,
  hiding small documentation/mutation-definition issues; skipped audit on H20
  left an unstated constraint unchecked. Strict mutation score is not proof of
  exhaustive spec coverage.

## Generic Mitigations to Consider

- Run a lightweight deterministic post-generation lint even when full audit is
  skipped: duplicate rows, comment/expected consistency, invalid/non-applicable
  mutants, advisory hint consistency.
- Add independent property/metamorphic/partition checks where the contract
  enables them; avoid relying solely on a duplicated algorithm helper.
- Validate generated mutations apply to the actual source and count only
  applicable mutants while warning on rejected definitions.
- Keep negative tests asserting documented exception classes, but consider
  adding secondary checks for distinct rejection clauses only when the public
  contract states distinct behaviors/messages.
- For skipped-audit suites, run targeted deterministic partition/boundary
  lenses or a cheap semantic review to catch metadata/row issues.
- Track advisory hint consistency separately from blocking coverage so
  already-asserted return/type properties are not reported contradictory.
- Add a generic negative-row domain-guard check: when public contract rules
  state unbounded digit/length/range acceptance, flag generated negative rows
  that impose unstated max-length/magnitude bounds or isolate them from the
  shared parametrized failure surface (e.g. split validation classes or add a
  deterministic contract check on negative inputs).
- In selective audit, keep lightweight value/parser risk checks active even
  when full audit is skipped, especially for suites with large negative input
  matrices or invented boundary rows.
