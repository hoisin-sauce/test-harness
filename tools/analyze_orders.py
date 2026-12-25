"""Evaluate prompt block orderings against real request dumps.

Reads JSON dumps written by file_patch_agent.call (AGENT_DUMP_PROMPTS=1),
splits each user message back into blocks by header, then replays several
orderings and measures how much of each request a prefix cache could reuse
(longest common prefix with the previous request).

Reports, per ordering: total reusable chars, share of the whole trace, and the
estimated prefill time saved at the measured rate (0.71 ms/token @ -ub 256).
"""
import json
import os
import sys
from pathlib import Path

HEADERS = [
    ("TASK SPEC:", "spec"),
    ("TARGET FILES", "targets"),
    ("FILE: ", "file"),
    ("STEP TO IMPLEMENT NOW:", "step"),
    ("CURRENT CONTENT", "content"),
    ("Return edits whose", "instr"),
    ("This file does not exist", "instr"),
    ("EXACT CURRENT DEFINITIONS", "defs"),
    ("MODEL-AUTHORED ANCHORS", "anchors"),
    ("MODEL-AUTHORED PLAN", "plan"),
    ("SYMBOL INDEX CONTEXT", "index"),
    ("THE VISIBLE TESTS STILL FAIL", "failure"),
    ("FAILING TEST SOURCE", "test"),
    ("Return only the JSON", "tail"),
]

ORDERS = {
    "legacy": ["spec", "targets", "file", "step", "content", "instr", "defs",
               "anchors", "plan", "index", "failure", "test", "tail"],
    "stable_first": ["spec", "targets", "file", "step", "instr", "defs", "content",
                     "anchors", "plan", "index", "test", "failure", "tail"],
    "content_last": ["spec", "targets", "file", "step", "instr", "defs",
                     "anchors", "plan", "index", "test", "content", "failure", "tail"],
    "failure_last": ["spec", "targets", "file", "step", "content", "instr", "defs",
                     "anchors", "plan", "index", "test", "failure", "tail"],
    "stable_plus_content_last": ["spec", "targets", "file", "step", "instr",
                                 "anchors", "plan", "index", "defs", "content",
                                 "test", "failure", "tail"],
}


def block_key(text):
    for h, k in HEADERS:
        if text.startswith(h):
            return k
    return "other"


def load(d):
    out = []
    for f in sorted(Path(d).glob("prompt_*.json")):
        msgs = json.loads(f.read_text(encoding="utf-8"))
        system = msgs[0]["content"] if msgs else ""
        user = msgs[1]["content"] if len(msgs) > 1 else ""
        blocks = user.split("\n\n")
        out.append((system, blocks))
    return out


def render(system, blocks, order):
    rank = {k: i for i, k in enumerate(order)}
    indexed = [(rank.get(block_key(b), 99), i, b) for i, b in enumerate(blocks)]
    ordered = [b for _, _, b in sorted(indexed)]
    return system + "\n" + "\n\n".join(ordered)


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def main():
    d = sys.argv[1]
    rows = load(d)
    total_chars = sum(len(render(s, b, ORDERS["legacy"])) for s, b in rows)
    print(f"requests {len(rows)}, total {total_chars:,} chars (~{total_chars//4:,} tok)\n")
    denom = total_chars or 1
    print(f"{'ordering':26} {'reused chars':>13} {'share':>7} {'~tok':>8} {'prefill saved':>14}")
    for name, order in ORDERS.items():
        prev = None
        reused = 0
        for s, b in rows:
            cur = render(s, b, order)
            if prev is not None:
                reused += lcp(prev, cur)
            prev = cur
        tok = reused / 4
        ms = tok * 0.71
        print(f"{name:26} {reused:13,} {100*reused/denom:6.1f}% {tok:8,.0f} {ms/1000:12.1f} s")
    print("\nNote: 'share' is of the whole trace; per-request reuse is what the server can skip.")


if __name__ == "__main__":
    raise SystemExit(main())
