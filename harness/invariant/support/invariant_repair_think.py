"""Two-stage repair: thinking budget first, then grammar-coerced JSON.

The repair turn used to be one call that had to reason AND emit JSON inside the
same budget - the failure we measured repeatedly (reasoning consumed the whole
cap, empty output, shape rejection).  This module splits it:

  1. ANALYSIS turn (thinking enabled, its own budget): explain why the tests
     failed and what the fix is.  No JSON is required.
  2. COERCION turn (thinking off, small cap, optional GBNF grammar): the
     analysis is fed back and the model must emit ONLY the JSON object.

A generic JSON GBNF is provided so the coercion can be grammar-constrained on
servers that accept `grammar` in the request body.
"""
from __future__ import annotations

import invariant_tests as it

JSON_GBNF = r'''
root   ::= object
object ::= "{" ws ( pair (ws "," ws pair)* )? ws "}"
pair   ::= string ws ":" ws value
value  ::= object | array | string | number | "true" | "false" | "null"
array  ::= "[" ws ( value (ws "," ws value)* )? ws "]"
string ::= "\"" char* "\""
char   ::= [^"\\] | "\\" escape
escape ::= ["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]
number ::= "-"? int frac? exp?
int    ::= "0" | [1-9] [0-9]*
frac   ::= "." [0-9]+
exp    ::= [eE] [+-]? [0-9]+
ws     ::= [ \t\n\r]*
'''

ANALYSIS_SYS = (
    "You diagnose failing pytest code and plan a fix. Think briefly, then "
    "answer with a short plan: which assertion or API use is wrong, and what "
    "exactly you will change. Do NOT write the final JSON yet."
)

COERCION_SYS = (
    "You convert a plan into the final JSON reply. Emit ONLY the JSON object "
    "with the same shape as before (tests + mutations). No prose, no markdown."
)

DEFAULT_THINKING_BUDGET = 800


def build_analysis_prompt(msgs: list[dict], prev_reply: str,
                          failures: list[dict]) -> list[dict]:
    block = "\n\n".join(
        f"TEST {f.get('name')} FAILED:\n{f.get('tail') or '(no output)'}"
        for f in failures)
    return list(msgs) + [
        {"role": "assistant", "content": (prev_reply or "")[:3000]},
        {"role": "user", "content": (
            "The tests above failed on the untouched workspace. Diagnose the "
            "failure and plan the fix (no JSON yet).\n\nPYTEST OUTPUT:\n"
            + block[:2500])},
    ]


def build_coercion_prompt(msgs: list[dict], prev_reply: str,
                          analysis: str) -> list[dict]:
    return list(msgs) + [
        {"role": "assistant", "content": (prev_reply or "")[:2000]},
        {"role": "user", "content": (
            "PLAN OF THE FIX:\n" + (analysis or "")[:2000] +
            "\n\nNow reply with ONLY the final JSON object (tests + mutations), "
            "same shape as before.")},
    ]


def repair_two_stage(chat_fn, msgs: list[dict], prev_reply: str,
                     failures: list[dict], *,
                     thinking_chat_fn=None,
                     thinking_budget: int = DEFAULT_THINKING_BUDGET,
                     n_predict: int = 2400,
                     grammar_fn=None) -> dict:
    """Analysis turn (thinking) followed by a coercion turn (JSON only).

    thinking_chat_fn(msgs, n) -> reply with thinking enabled (defaults to
    chat_fn).  grammar_fn(msgs, n) -> reply under a JSON grammar (optional;
    falls back to chat_fn).
    """
    think = thinking_chat_fn or chat_fn
    a_res = think(build_analysis_prompt(msgs, prev_reply, failures),
                  int(thinking_budget))
    analysis = (a_res.get("content") or "").strip()
    coerce = grammar_fn or chat_fn
    c_res = coerce(build_coercion_prompt(msgs, prev_reply, analysis), int(n_predict))
    gen = it.parse_generation(c_res.get("content") or "")
    return {
        "analysis": analysis[:2000],
        "analysis_predicted_n": int((a_res.get("timings") or {}).get("predicted_n") or 0),
        "coercion_predicted_n": int((c_res.get("timings") or {}).get("predicted_n") or 0),
        "analysis_error": a_res.get("error"),
        "coercion_error": c_res.get("error"),
        "generation": gen,
        "raw": (c_res.get("content") or "")[:4000],
    }
