from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## Verified: a fresh workspace now packs the visible test (dry run of v16's path)

Same code path as a real run, on a freshly seeded workspace:

    copied visible files: 1
    visible_test_paths: ['tests/test_ls_visible_test_ls3_api.py']
    pack_list: ['whack26/research/cache.py', 'whack26/research/pipeline.py',
                'tests/test_ls_visible_test_ls3_api.py']
    prefix chars: 30458 ~tokens 7614      (7046 without the test)
    contract present: True                ('must match the stored source')
    repair hint bytes: 966

So the executor's cached prefix contains the contract, and the per-phase repair
can quote the failing visible test verbatim.
"""
p.write_text(s, encoding="utf-8")

p2 = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\DECODE_LEVERS.md")
s2 = p2.read_text(encoding="utf-8")
s2 += """

## Expert cost with speculation off (k slope, MTP off)

7K prompt, 512-token generations, q8 KV, 2 reps, `--override-kv
qwen4exp.expert_used_count`:

| experts | decode tok/s |
|---:|---:|
| 8 | 58.7 |
| 4 | 62.1 |

Slope so far: 3.4 tok/s for 4 experts, i.e. the 8-expert path costs 6.8 tok/s of
58.7 = **11.6 % of decode**. That agrees with the MTP-5 k-slope (k=4 was +10 %)
and sets the hard ceiling for expert-kernel work at ~11 %; a kernel that
recovers a third of it is worth ~4 %, which is the same order as the
rows_per_block win already banked.
"""
p2.write_text(s2, encoding="utf-8")
print("recorded prefix verification + k slope")
