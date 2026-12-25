"""Run the standalone KVC prototype benchmark and validate/summarize its JSON.

Intended to be invoked through gpuq, for example:
    gpuq run --name kvc-proto --timeout 900 -- python tools/bench_kvc_proto.py --verify --bench

This script deliberately does not compile or invoke the GPU itself outside the
binary; the binary must be built beforehand with buildchain/kvc_proto/build_kvc_proto.bat.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXE = ROOT / "buildchain" / "kvc_proto" / "build" / "kvc_attn.exe"
DEFAULT_OUT = ROOT / "buildchain" / "kvc_proto" / "bench.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=str(DEFAULT_EXE))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--verify", action="store_true", default=True)
    ap.add_argument("--bench", action="store_true", default=True)
    ap.add_argument("--n-ids", default="512,2048,8192")
    ap.add_argument("--tokens", default="4096")
    ap.add_argument("--max-cells", default="65536")
    ap.add_argument("--warmup", default="5")
    ap.add_argument("--reps", default="30")
    ap.add_argument("--splits", default="32")
    ap.add_argument("--mode", default="3", help="0=legacy baseline, 1=warp-parallel, 2=GQA float32, 3=GQA fp16 mixed-dot (default)")
    ap.add_argument("--mem-floor", action="store_true")
    ap.add_argument("--seed", default="42")
    ap.add_argument("--peak-gbs", default="265")
    args = ap.parse_args(argv)
    exe = Path(args.exe)
    if not exe.exists():
        print(f"missing binary {exe}; run buildchain/kvc_proto/build_kvc_proto.bat first", file=sys.stderr)
        return 2
    cmd = [
        str(exe),
        "--out", str(Path(args.out)),
        "--n-ids", args.n_ids,
        "--tokens", str(args.tokens),
        "--max-cells", str(args.max_cells),
        "--warmup", str(args.warmup),
        "--reps", str(args.reps),
        "--splits", str(args.splits),
        "--mode", str(args.mode),
        "--seed", str(args.seed),
        "--peak-gbs", str(args.peak_gbs),
    ]
    if args.verify:
        cmd.append("--verify")
    if args.bench:
        cmd.append("--bench")
    if args.mem_floor:
        cmd.append("--mem-floor")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        return proc.returncode
    data = json.loads(Path(args.out).read_text(encoding="utf-8"))
    print("KVC prototype summary:")
    print(json.dumps({
        "device": data.get("device"),
        "append": data.get("append"),
        "attention": data.get("attention"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

