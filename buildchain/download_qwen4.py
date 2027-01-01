"""Download one main shard of a Qwen4-35B-A3B quant from HF.

The PLE shard (00002-of-00002) is byte-identical across every IQ2/IQ3/Q4 quant
in this repo (same sha256), so only the main shard needs downloading; the
existing local PLE file is reused.

Usage: python download_qwen4.py UD-IQ2_S
"""
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch\models\qwen4-35b-a3b-iq2xxs")


def tree():
    url = f"https://huggingface.co/api/models/{REPO}/tree/main?recursive=true"
    return json.load(urllib.request.urlopen(url, timeout=90))


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "UD-IQ2_S"
    rows = {x["path"]: x for x in tree() if x.get("type") == "file"}
    main_name = f"{variant}/Qwen4-35B-A3B-{variant}-00001-of-00002.gguf"
    if main_name not in rows:
        print("not found:", main_name)
        for p in rows:
            if p.startswith(variant + "/"):
                print("  ", p)
        return 2
    info = rows[main_name]
    size = info["size"]
    sha = (info.get("lfs") or {}).get("oid")
    dest_dir = ROOT / variant
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / Path(main_name).name
    url = f"https://huggingface.co/{REPO}/resolve/main/{main_name}"
    print(f"target {dest} ({size / 2**30:.2f} GiB)")
    if dest.exists() and dest.stat().st_size == size:
        print("already complete")
    else:
        tmp = dest.with_suffix(".part")
        done = tmp.stat().st_size if tmp.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
        mode = "ab" if done else "wb"
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, mode) as fh:
            while True:
                chunk = r.read(8 * 1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                print(f"\r{done * 100 / size:5.1f}%  {done / 2**30:.2f}/{size / 2**30:.2f} GiB",
                      end="", flush=True)
        print()
        os.replace(tmp, dest)
    if sha:
        h = hashlib.sha256()
        with open(dest, "rb") as fh:
            for blk in iter(lambda: fh.read(16 * 1024 * 1024), b""):
                h.update(blk)
        ok = h.hexdigest() == sha
        print("sha256", "OK" if ok else "MISMATCH", h.hexdigest()[:16])
        if not ok:
            return 3
    print("done", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
