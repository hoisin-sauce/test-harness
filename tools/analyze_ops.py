"""Summarise a GGML_OP_TIMING csv: per-op totals plus a grouped view.

Each op is bracketed by a HIP event pair, so tiny ops are inflated by roughly the
event overhead (~1-2 us). Read `ms_per_call` with that in mind: an op at ~2 us
with tens of thousands of calls is measurement floor, not real work.
"""
import csv
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else r"Z:\ivy-harness\research\bench\whack-arch\buildchain\ops-attrib-d1.csv"

rows = []
with open(path, encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        try:
            rows.append((r["op"], float(r["total_ms"]), float(r["share_pct"]), int(r["calls"])))
        except (KeyError, ValueError, TypeError):
            continue

rows.sort(key=lambda x: -x[1])
total = sum(r[1] for r in rows) or 1.0

print(f"{'op':<24}{'total_ms':>12}{'share%':>8}{'calls':>9}{'ms/call':>9}")
for op, ms, share, calls in rows:
    print(f"{op:<24}{ms:>12.1f}{100*ms/total:>8.2f}{calls:>9}{ms/calls:>9.3f}")

groups = defaultdict(float)
for op, ms, _, _ in rows:
    o = op.lower()
    if "mul_mat" in o:
        groups["matmul"] += ms
    elif "attn" in o or "flash" in o:
        groups["attention"] += ms
    elif "get_rows" in o:
        groups["get_rows (PLE/embd)"] += ms
    elif "norm" in o:
        groups["norm"] += ms
    elif "rope" in o:
        groups["rope"] += ms
    elif "soft_max" in o:
        groups["softmax"] += ms
    elif "add" in o or "mul" in o or "scale" in o:
        groups["elementwise"] += ms
    else:
        groups["other: " + op] += ms

print("\n--- grouped")
for k, v in sorted(groups.items(), key=lambda x: -x[1]):
    print(f"{k:<28}{v:>11.1f} ms{100*v/total:>8.2f}%")
