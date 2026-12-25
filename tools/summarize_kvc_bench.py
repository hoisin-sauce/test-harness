"""Render buildchain/kvc_proto/bench.json as a concise Markdown summary."""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "buildchain" / "kvc_proto" / "bench.json"
d = json.loads(p.read_text(encoding="utf-8"))
dev = d["device"]
print(f"Device: {dev['name']} | measured peak used: {dev['peak_dram_gbs']} GB/s ({dev.get('peak_source')})")
print()
print("Append (fused scale+FWHT+quantize+pack):")
print("| mode | median us | min us | tokens/s | GB/s | % peak |")
print("|---|---:|---:|---:|---:|---:|")
app = d["append"]
for mode in ("unrotated", "rotated"):
    r = app[mode]
    print(f"| {mode} | {r['median_us']:.2f} | {r['min_us']:.2f} | {r['tokens_per_s']:.0f} | {r['gbps']:.1f} | {r['pct_peak']:.1f} |")
print()
meth = d.get("methodology", {})
print(f"Sparse decode attention (16 query heads, 2 KV heads, head_dim 256, selected ids; "
      f"mode={meth.get('attn_mode', 'legacy')}, splits={meth.get('splits', 1)}, "
      f"flush={meth.get('flush_method', 'hipMemsetAsync')}):")
print("| n_ids | rotate | median us | logical GB/s | unique GB/s | % peak (unique) |")
print("|---:|---:|---:|---:|---:|---:|")
for a in d["attention"]:
    print(f"| {a['n_ids']} | {a['rotate']} | {a['median_us']:.2f} | {a['logical_gbps']:.2f} | {a['unique_gbps']:.2f} | {a['pct_peak_unique']:.2f} |")
if d.get("memory_floor"):
    print()
    print("Memory-path floor (same unique K/V bytes, no attention arithmetic):")
    print("| n_ids | median us | unique GB/s | % peak (unique) |")
    print("|---:|---:|---:|---:|")
    for f in d["memory_floor"]:
        print(f"| {f['n_ids']} | {f['median_us']:.2f} | {f['unique_gbps']:.2f} | {f['pct_peak_unique']:.1f} |")
