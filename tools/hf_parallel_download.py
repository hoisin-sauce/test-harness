#!/usr/bin/env python3
"""Parallel ranged download of a Hugging Face file (12 streams, chunked, resumable).

Chunks land in <out>.parts/ as chunk-NNNN; when all are complete they are
concatenated to the output path and verified. Re-running skips complete
chunks (server ETag-independent, plain Range GETs).

Usage: python tools/hf_parallel_download.py URL OUT [--workers 12] [--chunk-mb 256]
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def head_size(url: str) -> tuple[int, str | None]:
    r = requests.head(url, allow_redirects=True, timeout=60)
    r.raise_for_status()
    return int(r.headers["Content-Length"]), r.headers.get("ETag")


def fetch_chunk(url: str, idx: int, start: int, end: int, part_dir: Path, workers: int) -> Path:
    final = part_dir / f"chunk-{idx:04d}"
    if final.with_suffix(".ok").exists() and final.stat().st_size == end - start + 1:
        return final
    tmp = final.with_suffix(".tmp")
    expect = end - start + 1
    # resume from what we have
    have = tmp.stat().st_size if tmp.exists() else 0
    if have >= expect:
        tmp.rename(final)
        final.with_suffix(".ok").write_bytes(b"")
        return final
    headers = {"Range": f"bytes={start + have}-{end}"}
    with requests.get(url, headers=headers, stream=True, timeout=120) as r:
        r.raise_for_status()
        if r.status_code != 206 and have:
            have = 0  # server ignored the range; restart the chunk
        with open(tmp, "r+b" if tmp.exists() else "wb") as f:
            if have:
                f.seek(have)
            got = have
            t0 = time.time()
            last = got
            for chunk in r.iter_content(chunk_size=8 << 20):
                if not chunk:
                    continue
                f.write(chunk)
                got += len(chunk)
                if time.time() - t0 > 30:
                    speed = (got - last) / 30 / 1e6
                    print(f"  chunk {idx}: {got / 1e9:.2f} GB ({speed:.1f} MB/s)", flush=True)
                    t0, last = time.time(), got
            f.flush()
            os.fsync(f.fileno())
    if got != expect:
        raise IOError(f"chunk {idx}: {got} of {expect} bytes")
    tmp.rename(final)
    final.with_suffix(".ok").write_bytes(b"")
    return final


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunk-mb", type=int, default=256)
    args = ap.parse_args()

    size, etag = head_size(args.url)
    print(f"size: {size / 2**30:.2f} GiB ({size} bytes), etag {etag}")
    chunk = args.chunk_mb << 20
    n_chunks = (size + chunk - 1) // chunk
    part_dir = args.out.with_suffix(args.out.suffix + ".parts")
    part_dir.mkdir(parents=True, exist_ok=True)
    ranges = []
    for i in range(n_chunks):
        start = i * chunk
        end = min(start + chunk, size) - 1
        ranges.append((i, start, end))
    print(f"{n_chunks} chunks of {chunk / 2**20:.0f} MiB, {args.workers} streams")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_chunk, args.url, i, s, e, part_dir, args.workers)
                for i, s, e in ranges]
        for f in futs:
            f.result()
    dt = time.time() - t0
    print(f"chunks complete in {dt / 60:.1f} min ({size / dt / 1e6:.1f} MB/s avg)")
    with open(args.out, "wb") as out:
        for i, s, e in ranges:
            with open(part_dir / f"chunk-{i:04d}", "rb") as src:
                left = e - s + 1
                while left:
                    buf = src.read(min(64 << 20, left))
                    if not buf:
                        raise IOError(f"chunk {i}: short read during assembly")
                    out.write(buf)
                    left -= len(buf)
        out.flush()
        os.fsync(out.fileno())
    got = args.out.stat().st_size
    if got != size:
        raise SystemExit(f"assembled {got} bytes, expected {size}")
    print(f"OK: {args.out} ({got / 2**30:.2f} GiB) in {dt / 60:.1f} min download + assembly")


if __name__ == "__main__":
    main()
