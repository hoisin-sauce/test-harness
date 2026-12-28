"""Prompt/held-out-fixture contamination scanner.

Generic helper used by hygiene gates to detect held-out fixture vocabulary in
production prompt text or prompt module string constants.  It performs literal
boundary checks, normalized answer/mutant phrase checks, and a distinctive-token
overlap check against a machine-readable vocabulary manifest.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path


def load_vocabulary_manifest(path: Path | str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("vocabulary manifest must be a JSON object")
    return data


def normalize_tokens(text: object) -> list[str]:
    return re.findall(r"[a-z0-9_]+", str(text or "").lower())


def _boundary_hit(term: str, low: str) -> bool:
    t = str(term or "").strip().lower()
    if not t:
        return False
    pat = r"(?<![a-z0-9_])" + re.escape(t) + r"(?![a-z0-9_])"
    return re.search(pat, low) is not None


def _phrase_tokens_hit(phrase: object, tokens: list[str]) -> bool:
    pt = normalize_tokens(phrase)
    if not pt or len(tokens) < len(pt):
        return False
    width = len(pt)
    return any(tokens[i:i + width] == pt for i in range(len(tokens) - width + 1))


def find_contamination(text: object, manifest: dict,
                        *, min_phrase_tokens: int = 4) -> dict:
    raw = str(text or "")
    low = raw.lower()
    tokens = normalize_tokens(raw)
    literal_terms: list[str] = []
    for key in ("packages", "modules", "symbols", "constants", "error_names",
                "gold_test_names"):
        for term in manifest.get(key) or []:
            if _boundary_hit(str(term), low) and str(term) not in literal_terms:
                literal_terms.append(str(term))
    answer_hits: list[str] = []
    for phrase in manifest.get("answer_phrases") or []:
        if len(normalize_tokens(phrase)) < min_phrase_tokens:
            continue
        if _phrase_tokens_hit(phrase, tokens):
            answer_hits.append(phrase)
    mutant_hits: list[str] = []
    for phrase in manifest.get("mutant_descriptions") or []:
        if len(normalize_tokens(phrase)) < min_phrase_tokens:
            continue
        if _phrase_tokens_hit(phrase, tokens) or str(phrase).lower() in low:
            mutant_hits.append(phrase)
    semantic_hits: list[str] = []
    for term in manifest.get("semantic_terms") or []:
        if _boundary_hit(str(term), low) or _phrase_tokens_hit(term, tokens):
            semantic_hits.append(str(term))
    hits = {
        "literal_terms": literal_terms,
        "answer_phrases": answer_hits,
        "mutant_descriptions": mutant_hits,
        "semantic_terms": semantic_hits,
    }
    total = sum(len(v) for v in hits.values())
    return {"ok": total == 0, "hits": hits, "total_hits": total}


def prompt_module_strings(path: Path | str) -> list[str]:
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append(node.value)
    return out
