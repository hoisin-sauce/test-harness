"""Discovery, resolution and provenance for local llama-server kernel builds.

Kernel builds are discovered generically from ``<root>/buildchain/build-*``
directories that contain a llama-server executable.  No build names are
hardcoded in this module.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

_EXE_NAMES = ("llama-server.exe", "llama-server")
_BUILD_SUBDIRS = ("bin", "")
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


class KernelError(ValueError):
    """Raised when a kernel specification cannot be resolved."""


def make_slug(value: object, *, fallback: str = "kernel") -> str:
    text = _SLUG_RE.sub("_", str(value or "").strip()).strip("._-")
    return text[:80] or fallback


def find_server_executable(build_dir: str | Path) -> Path | None:
    base = Path(build_dir)
    for sub in _BUILD_SUBDIRS:
        folder = base / sub if sub else base
        for name in _EXE_NAMES:
            candidate = folder / name
            if candidate.is_file():
                return candidate
    return None


def discover_kernels(root: str | Path) -> list[dict[str, Any]]:
    """List build directories under ``buildchain`` with a server binary."""
    buildchain = Path(root) / "buildchain"
    if not buildchain.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for child in sorted(buildchain.iterdir()):
        if not child.is_dir():
            continue
        exe = find_server_executable(child)
        if exe is None:
            continue
        found.append({
            "name": child.name,
            "label": child.name,
            "build_dir": str(child.resolve()),
            "exe": str(exe.resolve()),
            "path": str(child.resolve()),
        })
    return found


def _read_manifest(build_dir: Path) -> tuple[dict[str, Any], str | None]:
    manifest = build_dir / "kernel.json"
    if not manifest.is_file():
        return {}, None
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        return {}, f"{manifest.name}: {exc}"
    if not isinstance(data, dict):
        return {}, f"{manifest.name}: expected JSON object"
    return data, None


def _sha256_file(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def probe_kernel_version(exe: Path) -> dict[str, Any]:
    """Best-effort ``--version`` capture; resolution never fails on this."""
    try:
        proc = subprocess.run(
            [str(exe), "--version"],
            cwd=str(exe.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except subprocess.TimeoutExpired:
        return {"text": "", "returncode": None, "error": "timeout"}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"text": "", "returncode": None, "error": f"{type(exc).__name__}: {exc}"}
    text = ((proc.stdout or "") + (proc.stderr or "")).strip()
    return {"text": text[:4000], "returncode": proc.returncode, "error": None}


def _resolve_existing(spec: str, root: Path) -> Path:
    raw = Path(spec)
    candidates = [raw] if raw.is_absolute() else [
        root / "buildchain" / raw,
        root / raw,
        raw,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    names = ", ".join(item["name"] for item in discover_kernels(root)) or "none"
    raise KernelError(
        f"kernel not found: {spec!r} (discovered builds: {names})")


def resolve_kernel(spec: str | Path, root: str | Path, *,
                   probe_version: bool = True) -> dict[str, Any]:
    """Resolve a build directory, server executable, or buildchain name."""
    root_path = Path(root).resolve()
    target = _resolve_existing(str(spec), root_path)
    if target.is_file():
        exe = target
        build_dir = target.parent.parent if target.parent.name.lower() == "bin" else target.parent
    elif target.is_dir():
        build_dir = target
        exe = find_server_executable(build_dir)
        if exe is None:
            raise KernelError(
                f"kernel build has no llama-server executable: {build_dir}")
        exe = exe.resolve()
    else:
        raise KernelError(f"kernel path is not a file or directory: {target}")

    manifest, manifest_error = _read_manifest(build_dir)
    label = str(manifest.get("label") or "").strip() or build_dir.name or exe.stem
    try:
        stat = exe.stat()
        size = int(stat.st_size)
        mtime = float(stat.st_mtime)
    except OSError:
        size = None
        mtime = None
    return {
        "name": label,
        "label": label,
        "slug": make_slug(label),
        "build_dir": str(build_dir.resolve()),
        "path": str(build_dir.resolve()),
        "exe": str(exe),
        "sha256": _sha256_file(exe),
        "size": size,
        "mtime": mtime,
        "version": (probe_kernel_version(exe) if probe_version else {
            "text": "", "returncode": None, "error": "skipped"}),
        "manifest": manifest,
        "manifest_error": manifest_error,
    }


def resolve_kernels(specs: list[str] | tuple[str, ...], root: str | Path,
                    *, probe_version: bool = True) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for spec in specs:
        kernel = resolve_kernel(spec, root, probe_version=probe_version)
        key = (kernel["label"], kernel["exe"])
        if key in seen:
            continue
        seen.add(key)
        out.append(kernel)
    if not out:
        raise KernelError("no kernel builds selected")
    return out
