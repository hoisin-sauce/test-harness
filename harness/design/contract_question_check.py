"""Quick contract check for clarifying questions already answered by the contract.

The design stage can ask clarifying questions from its D1C contract or from the
alignment supervisor.  Some of those questions are already explicitly answered
by the initial API contract itself (ordering, type acceptance, private/public
constants, error types, and so on).  This module runs a small, citation-checked
model turn over ONLY the contract and the questions.  A question is resolved
only when the model marks it answered and quotes evidence that literally occurs
in an explicit contract clause.  ``open_questions``/``questions`` fields are
excluded from the evidence corpus so a question can never cite itself.
"""
from __future__ import annotations

import json
import re

STAGE = "contract clarification check"
SHAPE = ('{"resolved":[{"id":"Q1","answered":true,'
         '"answer":"direct answer from the contract",'
         '"evidence":"exact clause text from the contract"}]}')

SYSTEM = (
    "You are doing a quick consistency check between an initial API CONTRACT and "
    "clarifying questions raised about it. Decide only whether each question is "
    "already EXPLICITLY answered by the contract's own clauses (signatures, "
    "parameters, returns, raises, behavior, testability, assumptions). "
    "Use the contract text only: do not use the task spec, visible tests, outside "
    "assumptions or general convention. "
    "Mark answered=true only when a contract clause directly resolves the "
    "question's alternatives or ambiguity. Quote that clause verbatim as evidence; "
    "do not paraphrase. If the contract is silent, partial, truncated, "
    "contradictory, or leaves a design choice open, mark answered=false. "
    "Keep every question id exactly as given. Reply with ONLY JSON: " + SHAPE
)

_WS_RE = re.compile(r"\s+")
_QUOTE_WRAP_RE = re.compile(r'^[\'"`]+|[\'"`]+$')
_LABEL_RE = re.compile(r"^(?:behavior|returns|raises|testability|"
                       r"parameter\s+\S+|signature)\s*:\s*", re.I)


def _text(value: object) -> str:
    return str(value or "").strip()


def _strs(value: object) -> list[str]:
    out: list[str] = []
    if isinstance(value, str) and value.strip():
        out.append(value.strip())
    elif isinstance(value, list):
        for item in value:
            out.extend(_strs(item))
    elif isinstance(value, dict):
        for item in value.values():
            out.extend(_strs(item))
    return out


def _exports(contract: object) -> list[dict]:
    if not isinstance(contract, dict):
        return []
    raw = contract.get("exports")
    return [e for e in raw if isinstance(e, dict)] if isinstance(raw, list) else []


def contract_clauses(contract: object) -> list[dict]:
    """Explicit, citable clauses from the initial contract (no questions)."""
    clauses: list[dict] = []
    for exp in _exports(contract):
        symbol = _text(exp.get("symbol") or exp.get("name"))
        module = _text(exp.get("module"))
        for field in ("signature", "returns", "testability"):
            value = _text(exp.get(field))
            if value:
                clauses.append({"symbol": symbol, "module": module,
                                "field": field, "text": value})
        for field in ("raises", "behavior"):
            for value in _strs(exp.get(field)):
                clauses.append({"symbol": symbol, "module": module,
                                "field": field, "text": value})
        params = exp.get("parameters")
        if isinstance(params, dict):
            for name, value in params.items():
                value = _text(value)
                if value:
                    clauses.append({"symbol": symbol, "module": module,
                                    "field": f"parameter {name}",
                                    "text": value})
        for field in ("constants", "exceptions", "protocols", "value",
                      "value_kind", "bases", "when", "methods", "attributes",
                      "out_of_scope", "defaults", "keyword_only"):
            for value in _strs(exp.get(field)):
                clauses.append({"symbol": symbol, "module": module,
                                "field": field, "text": value})
    if isinstance(contract, dict):
        for field in ("testability", "assumptions"):
            for value in _strs(contract.get(field)):
                clauses.append({"symbol": "", "module": "",
                                "field": field, "text": value})
    return clauses


def _norm(value: object) -> str:
    return _WS_RE.sub(" ", str(value or "")).strip().casefold()


def _evidence_corpus(contract: object) -> str:
    return "\n".join(_norm(c["text"]) for c in contract_clauses(contract))


def valid_reply(obj: object) -> bool:
    return isinstance(obj, dict) and isinstance(obj.get("resolved"), list)


def _render_contract(contract: object) -> str:
    clauses = contract_clauses(contract)
    if not clauses:
        return "(empty contract)"
    lines: list[str] = []
    current = None
    for c in clauses:
        head = c["module"] or ""
        if c["symbol"]:
            head = f"{head}.{c['symbol']}" if head else c["symbol"]
        if head != current:
            lines.append(f"### {head or 'contract'}")
            current = head
        lines.append(f"- {c['text']}")
    return "\n".join(lines)[:12000]


def raw_contract_questions(o: object) -> list[dict]:
    """Collect open_questions/questions entries from the D1C payload/contract."""
    raw: list = []
    for container in (o, o.get("api_contract") if isinstance(o, dict) else None):
        if not isinstance(container, dict):
            continue
        for key in ("open_questions", "questions"):
            val = container.get(key)
            if isinstance(val, list):
                raw.extend(val)
    out: list[dict] = []
    for q in raw:
        if isinstance(q, str) and q.strip():
            out.append({"text": q.strip()})
        elif isinstance(q, dict):
            out.append(q)
    return out


def messages(contract: object, questions: list[dict]) -> list[dict]:
    q_payload = [{"id": _text(q.get("id")), "text": _text(q.get("text"))}
                 for q in questions if isinstance(q, dict)]
    user = (
        "INITIAL API CONTRACT (explicit clauses; quote only the text after '- '):\n"
        + _render_contract(contract)
        + "\n\nCLARIFYING QUESTIONS:\n"
        + json.dumps(q_payload, ensure_ascii=False, separators=(",", ":"))
        + "\n\nReturn one resolved entry for every question id. Evidence must be a "
        "verbatim clause from the API CONTRACT above."
    )
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]


def _valid_evidence(evidence: str, contract: object) -> bool:
    corpus = _evidence_corpus(contract)
    if not corpus:
        return False
    raw = _QUOTE_WRAP_RE.sub("", _text(evidence))
    candidates = {_norm(raw)}
    no_label = _LABEL_RE.sub("", raw)
    candidates.add(_norm(no_label))
    return any(len(c) >= 8 and c in corpus for c in candidates)


def apply_reply(obj: object, questions: list[dict], contract: object
                ) -> tuple[list[dict], list[dict], list[dict]]:
    """Return ``(kept_questions, resolved_questions, rejected_entries)``."""
    kept_src = [q for q in questions if isinstance(q, dict)]
    if not valid_reply(obj):
        return kept_src, [], []
    by_id = {_text(q.get("id")): q for q in kept_src if _text(q.get("id"))}
    resolved: list[dict] = []
    resolved_ids: set[str] = set()
    rejected: list[dict] = []
    for entry in (obj or {}).get("resolved") or []:
        if not isinstance(entry, dict):
            rejected.append({"reason": "entry is not an object"})
            continue
        qid = _text(entry.get("id"))
        q = by_id.get(qid)
        if q is None:
            rejected.append({"reason": "unknown question id", "id": qid})
            continue
        answered = entry.get("answered")
        if answered is True or str(answered).strip().lower() == "true":
            answer = _text(entry.get("answer"))
            evidence = _text(entry.get("evidence"))
            if len(answer) < 3:
                rejected.append({"reason": "missing answer", "id": qid})
                continue
            if not _valid_evidence(evidence, contract):
                rejected.append({"reason": "evidence not found in contract",
                                 "id": qid, "evidence": evidence[:180]})
                continue
            resolved.append({
                "id": qid,
                "text": _text(q.get("text")),
                "answer": answer[:1000],
                "evidence": evidence[:1000],
            })
            resolved_ids.add(qid)
    kept = [q for q in kept_src
            if _text(q.get("id")) not in resolved_ids]
    return kept, resolved, rejected


def check_questions(chat_fn, stage_ask, contract: object,
                    questions: list[dict], *, role: str = "planner"
                    ) -> tuple[list[dict], list[dict], dict]:
    """One-shot quick check; parse/validation failures fail closed (keep all)."""
    if not questions:
        return [], [], {"called": False, "ok": True, "resolved": [],
                        "rejected": [], "calls": []}
    obj, calls = stage_ask(
        chat_fn, messages(contract, questions), 700, valid_reply, retries=0,
        shape=SHAPE, stage=STAGE, role=role)
    kept, resolved, rejected = apply_reply(obj, questions, contract)
    meta = {"called": True, "ok": obj is not None, "resolved": resolved,
            "rejected": rejected, "calls": calls}
    return kept, resolved, meta
