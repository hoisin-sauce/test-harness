"""Freeze manifest and oracle/spec separation checks for held-out design fixtures.

The public task inputs (spec + visible probes) are frozen independently from the
clarification answer oracles.  Any intentional fixture change must update the
manifest hash explicitly; accidental drift fails the freeze test.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import design_heldout_cases as hc

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
MANIFEST_PATH = BUILDCHAIN / "design_heldout_freeze.json"
ANSWERS_DIR = BUILDCHAIN / "design_heldout_answers"
SCHEMA = "harness-heldout-freeze-v1"


def _canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)


def _sha_obj(obj: object) -> str:
    return hashlib.sha256(_canonical(obj).encode("utf-8")).hexdigest()


def case_hashes(case: dict) -> dict:
    return {
        "spec": _sha_obj(list(case.get("spec") or [])),
        "visible_tests": _sha_obj(list(case.get("visible_tests") or [])),
        "gold_files": _sha_obj(case.get("gold_files") or {}),
        "gold_contract": _sha_obj(case.get("gold_contract") or {}),
        "reference_invariants": _sha_obj(case.get("reference_invariants") or []),
        "gold_tests": _sha_obj(case.get("gold_tests") or []),
        "gold_mutations": _sha_obj(case.get("gold_mutations") or []),
    }


def answer_hashes(answers_dir: Path | str | None = None) -> dict:
    adir = Path(answers_dir) if answers_dir is not None else ANSWERS_DIR
    out: dict[str, str | None] = {}
    for case in hc.discover_cases():
        cid = case["id"]
        path = adir / f"{cid}.json"
        if not path.is_file():
            out[cid] = None
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        out[cid] = _sha_obj(data)
    return out


def compute_manifest() -> dict:
    return {
        "schema": SCHEMA,
        "cases": {c["id"]: case_hashes(c) for c in hc.discover_cases()},
        "answers": answer_hashes(),
    }


def verify_manifest(path: Path | str | None = None) -> dict:
    manifest_path = Path(path) if path is not None else MANIFEST_PATH
    if not manifest_path.is_file():
        return {"ok": False, "errors": [f"missing manifest {manifest_path}"],
                "diffs": []}
    frozen = json.loads(manifest_path.read_text(encoding="utf-8"))
    current = compute_manifest()
    diffs: list[dict] = []
    if frozen.get("schema") != SCHEMA:
        diffs.append({"field": "schema", "frozen": frozen.get("schema"),
                      "current": SCHEMA})
    for cid, current_fields in (current.get("cases") or {}).items():
        frozen_fields = (frozen.get("cases") or {}).get(cid) or {}
        for field, value in current_fields.items():
            if frozen_fields.get(field) != value:
                diffs.append({"case": cid, "field": field,
                              "frozen": frozen_fields.get(field),
                              "current": value})
    for cid in (frozen.get("cases") or {}):
        if cid not in (current.get("cases") or {}):
            diffs.append({"case": cid, "field": "case", "frozen": "present",
                          "current": "missing"})
    frozen_ans = frozen.get("answers") or {}
    current_ans = current.get("answers") or {}
    for cid, value in current_ans.items():
        if frozen_ans.get(cid) != value:
            diffs.append({"case": cid, "field": "answers",
                          "frozen": frozen_ans.get(cid), "current": value})
    return {"ok": not diffs, "errors": [], "diffs": diffs}


def _tokens(text: object) -> list[str]:
    return re.findall(r"[a-z0-9_]+", str(text or "").lower())


def oracle_spec_copied_phrases(case: dict, answers: object,
                               min_tokens: int = 8) -> list[dict]:
    """Return long verbatim answer phrases copied into the public spec."""
    entries = answers.get("clarifications") if isinstance(answers, dict) else None
    if not isinstance(entries, list):
        return []
    spec_tokens = _tokens(" ".join(str(x) for x in case.get("spec") or []))
    spec_shingles: set[str] = {
        " ".join(spec_tokens[i:i + min_tokens])
        for i in range(max(0, len(spec_tokens) - min_tokens + 1))
    }
    hits: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        ans_tokens = _tokens(entry.get("answer"))
        for i in range(max(0, len(ans_tokens) - min_tokens + 1)):
            phrase = " ".join(ans_tokens[i:i + min_tokens])
            if phrase in spec_shingles:
                hits.append({"id": entry.get("id"), "phrase": phrase})
                break
    return hits


def oracle_separation_problems(case: dict, answers: object,
                               min_tokens: int = 8) -> list[str]:
    hits = oracle_spec_copied_phrases(case, answers, min_tokens=min_tokens)
    return [f"answer {h['id']} phrase copied into spec: {h['phrase']}"
            for h in hits]
