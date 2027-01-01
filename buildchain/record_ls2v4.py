from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## ls2-v4: the plan step is fixed - model plan, no scripted fallback

    ls2_twoagent_v4.json
    ok False | plan_valid True | plan_fallback None
    plan phases: 4 (all written by the model)
      'Create retry policy module'
      'Route base through retry policy'
      'Record retry counts in metrics'
      'Verify imports and behavior'

    plan-phases  planner  prompt_n=81  predicted_n=2000   <- hit the new cap, lenient parse recovered it

That closes the three plan defects (wrong shape, truncation, silent fallback). The
remaining failures are code, not planning:

    visible 1  tests/test_research_arxiv.py::test_search_parses_atom_and_sends_expected_params
    hidden  1  test_ls_hidden_test_ls2_invariants.py::test_per_source_override_changes_backoff

The arxiv test broke when phase 2 routed `base` through the retry policy, and the
hidden invariant wants `SOURCE_RETRY` to change the backoff per source.

Two other things v4 shows:

- the live-anchor path is being exercised: phases 2 and 3 each ran two repairs at
  `prompt_n` ~1,900, which is the appended source window, not the 8.9k prefix;
- the run used `--max-phases 3` while the model's plan has 4 phases, so the
  model's own verification phase never ran. `ls2-selfplan-v5` runs all four.
"""
p.write_text(s, encoding="utf-8")
print("recorded ls2-v4: plan fixed, code still failing")
