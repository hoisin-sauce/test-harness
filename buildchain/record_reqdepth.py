from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## Per-request draft depth: the first attempt would not have worked

Enabling the `speculative.n_max` request field is only one of three links, and the
third one was missing. Traced end to end:

1. **request -> task params.** `eval_llama_cmpl_schema` builds a fresh
   `task_params`, copies `params.speculative = params_base.speculative`, then
   applies the request fields. So an override is per request with no leak, and
   the native `/completion` handler (`server-context.cpp:5364`) does apply it.

2. **task params -> slot draft params.** `server-context.cpp` computed
   `n_draft_max = slot.get_n_draft_max()`, which is only the remaining context
   space; the configured depth never entered. Patched:

       const int req_n_max = slot.task->params.speculative.draft.n_max;
       const int n_draft_max = req_n_max > 0 ? std::min(slot.get_n_draft_max(), req_n_max)
                                            : slot.get_n_draft_max();

3. **slot draft params -> the draft loop.** This is the one that would have
   silently done nothing. The cap is checked in each implementation's `draft()`,
   and only `common_speculative_impl_draft_simple` (speculative.cpp:441) honoured
   `dp.n_max`. **MTP has its own loop** (speculative.cpp:2245) which tested
   `params.n_max` alone:

       if (params.n_max <= (int) result.size()) {        // global only

   Patched to match the other implementation:

       if ((params.n_max <= (int) result.size()) ||
           (dp.n_max > 0 && dp.n_max <= (int) result.size())) {

Without that third change the value would have been parsed, capped into
`dp.n_max`, and then ignored: the harness would have sent `n_max=3` and still
drafted 8 tokens per step. The probe (`opt-req-depth2`) compares requested depth
3, 8 and absent on one prompt; if 3 and 8 do not differ in accepted length, the
path is still not live and must not be wired into the harness.

Also found while enabling the field: the upstream `#if 0` block is stale code,
not merely disabled. `speculative.n_min` is missing a closing paren, and the
ngram fields need a `common_json::get<uint16_t>` instantiation that this tree
does not define (link error). Only `n_max`, `n_min` and `p_min` are enabled.
"""
p.write_text(s, encoding="utf-8")
print("recorded the three-link analysis")
