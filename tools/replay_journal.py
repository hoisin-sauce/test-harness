"""Replay and verify a harness run journal produced by tools/run_journal.py.

Verifies the baseline snapshot hashes, applies each recorded file action in
order while checking before/after hashes and per-action state hashes, then
verifies the final workspace manifest matches the recorded run end.

Can also stop before/after an action and apply alternate edits in place to
test different outcomes on the reconstructed workspace.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import run_journal as rj  # noqa: E402


def _read_journal(path: Path) -> tuple[dict | None, list[dict], dict | None, list[dict]]:
    start = None
    actions: list[dict] = []
    end = None
    models: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        t = rec.get("type")
        if t == "run_start":
            start = rec
        elif t == "action":
            actions.append(rec)
        elif t == "model_state":
            models.append(rec)
        elif t == "run_end":
            end = rec
    return start, actions, end, models


def _apply_change(out: Path, change: dict, manifest: dict[str, str]) -> list[str]:
    errors: list[str] = []
    raw_path = change.get("path")
    if raw_path is None or not str(raw_path).strip():
        return ["change has empty path"]
    rel = rj._safe_rel_path(raw_path)
    if rel is None:
        return [f"change path escapes or is unsafe: {raw_path!r}"]
    p = out / rel
    if not rj._path_within(out, p):
        return [f"{rel}: change path escapes output directory"]
    cur = rj._sha256_file(p) if p.is_file() else None
    before = change.get("before_sha256")
    if cur != before:
        errors.append(f"{rel}: before hash mismatch: expected {before}, got {cur}")
        return errors
    after = change.get("after_sha256")
    if after is None:
        try:
            if p.exists():
                p.unlink()
        except OSError as exc:
            errors.append(f"{rel}: delete failed: {exc}")
            return errors
    else:
        content = change.get("after_content")
        content_b64 = change.get("after_content_b64")
        if content_b64 is not None:
            try:
                data = base64.b64decode(str(content_b64), validate=True)
            except Exception as exc:
                errors.append(f"{rel}: invalid after_content_b64: {exc}")
                return errors
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            except OSError as exc:
                errors.append(f"{rel}: write failed: {exc}")
                return errors
        elif content is not None:
            if not isinstance(content, str):
                errors.append(f"{rel}: after_content is not text")
                return errors
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "w", encoding="utf-8", newline="") as fh:
                    fh.write(content)
            except OSError as exc:
                errors.append(f"{rel}: write failed: {exc}")
                return errors
        else:
            msg = f"{rel}: missing after_content for replay"
            if change.get("content_error"):
                msg += f" (recording error: {change.get('content_error')})"
            errors.append(msg)
            return errors
    got = rj._sha256_file(p) if p.is_file() else None
    if got != after:
        errors.append(f"{rel}: after hash mismatch: expected {after}, got {got}")
    else:
        if after is None:
            manifest.pop(rel, None)
        else:
            manifest[rel] = after
    return errors


def replay(journal_path: str | Path, *, baseline: str | Path | None = None,
           out_dir: str | Path | None = None, stop_before: int | None = None,
           stop_after: int | None = None, apply_edits_file: str | Path | None = None,
           force: bool = False, list_only: bool = False) -> dict:
    journal_path = Path(journal_path)
    if not journal_path.exists():
        return {"ok": False, "error": f"journal not found: {journal_path}"}
    start, actions, end, models = _read_journal(journal_path)
    if start is None:
        return {"ok": False, "error": "journal has no run_start record"}
    if list_only:
        return {"ok": True, "actions": [
            {"seq": a.get("seq"), "actor": a.get("actor"),
             "reason": a.get("reason"), "phase": a.get("phase"),
             "stage": a.get("stage"),
             "files": [c.get("path") for c in a.get("changes") or []]}
            for a in actions],
            "model_states": len(models),
            "baseline_tree_sha256": start.get("baseline_tree_sha256"),
            "final_tree_sha256": (end or {}).get("final_tree_sha256")}
    base = Path(baseline) if baseline else None
    if base is None:
        snap = str(start.get("baseline_snapshot") or "")
        if snap:
            sp = Path(snap)
            if not sp.is_absolute():
                sp = (journal_path.parent / sp).resolve()
            base = sp
    if (base is None or not base.is_dir()) and journal_path.name.endswith(".jsonl"):
        sibling = journal_path.with_name(
            journal_path.name[:-len(".jsonl")] + ".baseline")
        if sibling.is_dir():
            base = sibling
    if base is None or not base.is_dir():
        return {"ok": False, "error": f"baseline directory not found: {base}"}
    if out_dir is None:
        out_dir = Path(tempfile.mkdtemp(prefix="journal-replay-"))
        cleanup = False
    else:
        out_dir = Path(out_dir)
        cleanup = False
        try:
            out_res, base_res = out_dir.resolve(), base.resolve()
        except OSError as exc:
            return {"ok": False, "error": f"cannot resolve out/baseline path: {exc}"}
        if (out_res == base_res or out_res.is_relative_to(base_res)
                or base_res.is_relative_to(out_res)):
            return {"ok": False,
                    "error": ("out_dir must not equal, contain, or be inside "
                              f"the baseline directory: {out_dir} vs {base}")}
    if out_dir.exists() and not out_dir.is_dir():
        return {"ok": False,
                "error": f"output path exists and is not a directory: {out_dir}"}
    if out_dir.exists():
        if not force:
            # allow an empty existing dir
            try:
                if any(out_dir.iterdir()):
                    return {"ok": False,
                            "error": f"output directory not empty: {out_dir} (use --force)"}
            except OSError as exc:
                return {"ok": False, "error": f"cannot inspect output directory: {exc}"}
        else:
            shutil.rmtree(out_dir, ignore_errors=True)
    shutil.copytree(base, out_dir, dirs_exist_ok=True,
                    ignore=rj._copy_ignore)
    base_manifest = rj.workspace_manifest(out_dir)
    expected = start.get("baseline_manifest") or {}
    baseline_ok = (base_manifest == expected)
    if not baseline_ok:
        missing = sorted(set(expected) - set(base_manifest))
        extra = sorted(set(base_manifest) - set(expected))
        changed = sorted(k for k in set(expected) & set(base_manifest)
                         if expected[k] != base_manifest[k])
        return {"ok": False, "baseline_ok": False,
                "error": "baseline manifest mismatch",
                "missing": missing[:50], "extra": extra[:50],
                "changed": changed[:50], "out_dir": str(out_dir)}
    manifest = dict(base_manifest)
    replayed = 0
    errors: list[str] = []
    stopped_at = None
    partial = stop_before is not None or stop_after is not None
    for action in actions:
        try:
            seq = int(action.get("seq") or 0)
        except (TypeError, ValueError):
            errors.append(f"action has invalid seq: {action.get('seq')!r}")
            break
        if stop_before is not None and seq >= int(stop_before):
            stopped_at = seq
            break
        if stop_after is not None and seq > int(stop_after):
            stopped_at = seq
            break
        changes = action.get("changes")
        if changes is not None and not isinstance(changes, list):
            errors.append(f"action {seq} changes is malformed")
            errors.append(f"action {seq} failed")
            break
        for change in changes or []:
            if not isinstance(change, dict):
                errors.append(f"action {seq} has malformed change entry")
                continue
            errors.extend(_apply_change(out_dir, change, manifest))
        if errors:
            errors.append(f"action {seq} failed")
            break
        want_state = action.get("state_sha256")
        got_state = rj.manifest_tree_hash(manifest)
        if not isinstance(want_state, str) or not want_state:
            errors.append(f"action {seq} missing state_sha256")
            break
        if want_state != got_state:
            errors.append(f"action {seq} state hash mismatch: expected {want_state}, got {got_state}")
            break
        replayed += 1
    final_ok = None
    if not errors and stopped_at is None:
        if end is None:
            if not partial:
                errors.append("journal has no run_end record (truncated?)")
        else:
            final_ok = (manifest == (end.get("final_manifest") or {})
                        and rj.manifest_tree_hash(manifest)
                        == end.get("final_tree_sha256"))
            if not final_ok:
                errors.append("final manifest/tree hash mismatch")
    alt_result = None
    if apply_edits_file and not errors:
        try:
            raw = json.loads(Path(apply_edits_file).read_text(encoding="utf-8"))
            edits = raw.get("edits") if isinstance(raw, dict) else raw
            import longscope_twoagent as ta
            before_alt = dict(manifest)
            applied, rejected = ta.apply_edits(
                out_dir, edits or [], stop_on_reject=False, max_edits=32, log=False)
            after_alt = rj.workspace_manifest(out_dir)
            changed_alt = {k: {"before": before_alt.get(k),
                               "after": after_alt.get(k)}
                           for k in sorted(set(before_alt) | set(after_alt))
                           if before_alt.get(k) != after_alt.get(k)}
            alt_result = {"applied": applied, "rejected": rejected,
                          "changed": changed_alt,
                          "state_sha256": rj.manifest_tree_hash(after_alt)}
            manifest = after_alt
        except Exception as exc:
            errors.append(f"alternate edits failed: {exc}")
    return {"ok": not errors, "baseline_ok": baseline_ok,
            "out_dir": str(out_dir), "actions_total": len(actions),
            "actions_replayed": replayed, "stopped_at": stopped_at,
            "model_states": len(models),
            "final_manifest_ok": final_ok,
            "state_sha256": rj.manifest_tree_hash(manifest),
            "alternate": alt_result, "errors": errors}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--journal", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--stop-before", type=int, default=None)
    ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--apply-edits", default=None,
                    help="JSON edits file to apply at the stop point")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    res = replay(args.journal, baseline=args.baseline, out_dir=args.out,
                 stop_before=args.stop_before, stop_after=args.stop_after,
                 apply_edits_file=args.apply_edits, force=args.force,
                 list_only=args.list)
    print(json.dumps(res, indent=1))
    return 0 if res.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
