"""Quantify prompt redundancy: how much of each request could be served from a
cached KV prefix?

Reads JSON dumps written by file_patch_agent.call when AGENT_DUMP_PROMPTS=1.
For each request it reports the longest common prefix with the immediately
preceding request and with any earlier request, in characters and in an
approximate token count (chars/4).
"""
import json
import os
import sys
from pathlib import Path


def text_of(messages):
    return "\n".join(m.get("content", "") for m in messages)


def lcp_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def main():
    d = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("AGENT_DUMP_DIR", "prompt_dumps"))
    files = sorted(d.glob("prompt_*.json"))
    if not files:
        print("no dumps in", d)
        return 1
    prompts = []
    for f in files:
        try:
            prompts.append(text_of(json.loads(f.read_text(encoding="utf-8"))))
        except Exception:
            pass
    total = sum(len(p) for p in prompts)
    prev_hits = 0
    best_hits = 0
    rows = []
    for i, p in enumerate(prompts):
        prev = lcp_len(prompts[i - 1], p) if i else 0
        best = 0
        best_j = -1
        for j in range(i):
            l = lcp_len(prompts[j], p)
            if l > best:
                best, best_j = l, j
        prev_hits += prev
        best_hits += best
        rows.append((i, len(p), prev, best, best_j))
    print(f"requests: {len(prompts)}")
    denom = total or 1
    print(f"total prompt chars: {total:,}  (~{total // 4:,} tokens)")
    print(f"reusable vs previous request: {prev_hits:,} chars "
          f"({100 * prev_hits / denom:.1f} %)  (~{prev_hits // 4:,} tokens)")
    print(f"reusable vs best earlier  : {best_hits:,} chars "
          f"({100 * best_hits / denom:.1f} %)  (~{best_hits // 4:,} tokens)")
    print()
    print(f"{'#':>4} {'chars':>8} {'~tok':>7} {'prevLCP':>8} {'bestLCP':>8} {'from':>5}")
    for i, n, prev, best, j in rows[:25]:
        print(f"{i:>4} {n:>8,} {n // 4:>7,} {prev:>8,} {best:>8,} {j:>5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
