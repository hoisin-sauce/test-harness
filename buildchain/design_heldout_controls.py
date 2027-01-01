"""Grading-only paired controls for the held-out design benchmark.

Each control declares the exact outcome class expected from the generic
contract/invariant graders.  These controls never enter model prompts.
"""
from __future__ import annotations

import copy

import design_heldout_bench as dh

PARAPHRASES: dict[str, list[str]] = {
    "H1_recent_window": [
        "RecentWindow(capacity) raises ValueError for any capacity that is not "
        "an integer (bools rejected) or is below 1; push(item) appends an item, "
        "evicts the oldest item when the capacity would be exceeded, and returns "
        "None; items() returns a fresh snapshot ordered from oldest to newest "
        "and the window never exceeds capacity.",
        "Creating RecentWindow with a non-positive or non-int capacity "
        "(including bools) raises ValueError; push adds each item and evicts "
        "the oldest once more than capacity items exist, returning None; "
        "items() produces a fresh copy in oldest-first order and len(items()) "
        "is always at most capacity.",
        "RecentWindow(capacity) validates that capacity is an integer >= 1 and "
        "not a bool, else ValueError; push(item) appends item and evicts the "
        "oldest entry when the bound is exceeded, yielding None; items() returns "
        "a fresh ordered copy (oldest first) and the capacity bound is never "
        "exceeded.",
    ],
    "H2_discount_cents": [
        "discount_cents(cents, percent, *, minimum=0) validates that cents and "
        "minimum are integers >= 0 and percent is an integer in 0 through 100 "
        "(bool rejected), else ValueError; it subtracts the integer floor of "
        "cents * percent // 100, clamps the result below by minimum, defaults "
        "minimum to 0, and returns max(minimum, cents) at percent 0 and minimum "
        "at percent 100.",
        "For discount_cents(cents, percent, *, minimum=0), non-integer or "
        "negative cents/minimum or non-integer/out-of-range percent (bool "
        "included) raise ValueError; the returned int is max(minimum, cents - "
        "cents * percent // 100); minimum defaults to 0; at percent = 0 the "
        "result is max(minimum, cents), and at percent = 100 it is minimum.",
        "discount_cents checks that cents, percent and minimum are ints and not "
        "bools and in valid ranges, otherwise ValueError; the result is clamped "
        "below by minimum (default 0) after subtracting integer floor division "
        "percent * cents // 100, with percent=0 returning max(minimum, cents) "
        "and percent=100 returning minimum, always an int.",
    ],
    "H3_slugify": [
        "slugify(text, *, max_len=None) raises ValueError unless text is a "
        "string and max_len is None or an integer >= 1 (not a bool); it "
        "lowercases the input, replaces each non-alphanumeric run with a single "
        "hyphen, strips leading and trailing hyphens, and when max_len is set "
        "truncates to at most that many characters and removes any trailing "
        "hyphen left by truncation.",
        "For slugify, invalid text types or max_len values raise ValueError "
        "(max_len must be None or a positive integer, bools rejected); the "
        "output is a lowercased hyphen-joined string with non alphanumeric "
        "separators collapsed and leading/trailing hyphens stripped, then "
        "truncated to max_len characters with any trailing hyphen removed.",
        "slugify lowercases text and converts every maximal "
        "alphanumeric-disallowed run to one hyphen after stripping surrounding "
        "hyphens; max_len defaults to None and when given must be an int >= 1 "
        "else ValueError for non-str text or invalid max_len; too-long slugs "
        "are truncated to max_len with a trailing hyphen removed.",
    ],
    "H4_get_with_retries": [
        "get_with_retries(client, url, *, sleep=lambda s: None, retries=2) "
        "calls client.get(url) up to retries+1 times, retrying statuses in "
        "RETRYABLE (429, 500, 502, 503, 504), sleeping exact BACKOFF delays "
        "(0.1, 0.2) clamped to the last delay; returns first non-retryable "
        "response, raises SourceError immediately for other >=400 statuses "
        "without retrying, and raises SourceError once retries are exhausted.",
        "With default retries=2 and no-op sleep, get_with_retries invokes "
        "client.get(url) no more than retries+1 attempts; retryable code "
        "429/500/502/503/504 statuses in RETRYABLE cause sleep with BACKOFF "
        "entries clamped at the final delay, the first non-retryable response "
        "is returned, and SourceError is raised immediately for any other >=400 "
        "status or after retry exhaustion.",
        "get_with_retries(client, url, *, sleep=lambda s: None, retries=2) "
        "calls client.get(url) with attempts equal to retries + 1; each "
        "retryable status in RETRYABLE (429, "
        "500, 502, 503, 504) sleeps for BACKOFF (0.1, 0.2) with the index "
        "clamped to the last delay before retrying; a non-retryable response is "
        "returned, a different >=400 status raises SourceError immediately "
        "without retry, and exhausted retries raise SourceError.",
    ],
    "H5_window_limiter": [
        "WindowLimiter(limit, window, clock) raises ValueError unless limit and "
        "window are ints (not bools) >= 1 and clock is callable; it computes "
        "window_index = int(clock() // window), tracks counts per key and "
        "window; allow(key) returns True and increments count while count < "
        "limit, else False without consuming quota; a new window resets each "
        "key's count, old counts are discarded, and keys are independent.",
        "For WindowLimiter, limit and window must be integers >= 1 and not "
        "bools otherwise ValueError, while clock must be a zero-arg callable; "
        "window index is int(clock() // window) and per key window counts are "
        "stored; allow(key) yields True with count increment when under limit "
        "and False otherwise without consuming quota; entering a new window "
        "resets counts, old window counts are never consulted, and each key is "
        "independent.",
        "WindowLimiter validates limit/window ints >=1 not bools and callable "
        "clock with ValueError; allow(key) returns True and increments count "
        "until limit per key per window, then False; counts keyed by (key, "
        "window index int(clock() // window)) are independent for keys; a new "
        "window resets that key and discards old window counts.",
    ],
    "H6_interval_merge": [
        "merge_intervals(spans) raises ValueError unless spans is a list or "
        "tuple of (start, end) pairs whose endpoints are integers (bools "
        "rejected) with start <= end; it leaves the input unchanged, returns a "
        "new list of tuples sorted by start, merges overlapping or touching "
        "intervals, and returns [] for empty input while handling adjacent, "
        "nested and duplicate intervals.",
        "Given spans as a list/tuple of valid integer pair intervals (not bool "
        "endpoints, start <= end), merge_intervals does not mutate its input "
        "and returns a new sorted list of tuples or raises ValueError for "
        "invalid input; overlapping and touching spans merge, empty input "
        "yields [], and adjacent, nested or duplicate intervals are normalized.",
        "merge_intervals validates that spans is a list or tuple of (start, "
        "end) integer pairs (bool values disallowed) with start <= end and "
        "otherwise raises ValueError; returns a fresh sorted list of tuples "
        "while never mutating the input; intervals that overlap or touch are "
        "merged; empty spans returns [] and adjacent, duplicate, nested "
        "outliers are normalized.",
    ],
    "H7_brackets_balanced": [
        "brackets_balanced(text) raises ValueError unless text is a string; "
        "it returns True when the characters ()[]{} form properly nested pairs "
        "with each opening matched by the same closing type, returns False for "
        "unmatched or misordered brackets, ignores non-bracket characters, and "
        "returns True for an empty string or text with no brackets.",
        "For brackets_balanced, non-str text raises ValueError; scan only the "
        "bracket characters ()[]{} while ignoring other characters, return "
        "True if every opener has a matching closer of the same type in "
        "properly nested order and False otherwise, with empty text or text "
        "containing no brackets returning True.",
        "brackets_balanced validates that text is a str and otherwise raises "
        "ValueError; it scans ()[]{} as nested bracket pairs, returns False on "
        "any mismatch or unclosed bracket and True when balanced, ignores all "
        "non-bracket characters, and accepts empty input or input with no "
        "bracket characters as True.",
    ],
    "H8_run_length_encode": [
        "encode_runs(text) raises ValueError unless text is a string; it "
        "returns a list of (character, count) tuples for each maximal "
        "consecutive run in first-seen order, and an empty string returns [].",
        "For encode_runs, non-str text raises ValueError; scan text and emit "
        "one (char, count) tuple per consecutive run preserving sequence "
        "order, returning [] (an empty list) for empty text, and joining each "
        "char repeated count times recovers the input.",
        "encode_runs returns a list of pairs (character, run length) for "
        "maximal runs in ordered first-seen sequence; invalid non-str text "
        "raises ValueError and empty input gives [].",
    ],
    "H9_transpose_matrix": [
        "transpose(matrix) raises ValueError unless matrix is a list of "
        "equal-length non-empty row lists (or empty list returning []); it "
        "returns a new list of rows corresponding to the input columns "
        "without mutating the input.",
        "For transpose, matrix must be a list whose rows are non-empty lists "
        "of the same length or an empty list; invalid input raises ValueError; "
        "output is a new transposed list of lists using input columns as rows, "
        "leaving input unchanged.",
        "transpose(matrix) validates matrix as a rectangular list of non-empty "
        "row lists and raises ValueError for ragged rows, returning a fresh "
        "transposed list of row lists (each list is another input column) with "
        "the original matrix unchanged; an empty matrix yields [].",
    ],
    "H10_luhn_valid": [
        "luhn_valid(number) requires number to be a non-empty string of ASCII "
        "digits and otherwise raises ValueError; walking right to left, it "
        "doubles every second digit, subtracting 9 when the doubled value "
        "exceeds 9, sums the digits, and returns True if the sum is a multiple "
        "of 10 else False.",
        "For luhn_valid, invalid non-str/non-digit or empty number raises "
        "ValueError; process digits from the right doubling alternate digits "
        "at odd indices and subtracting 9 above 9, then return True when total "
        "mod 10 is zero and False otherwise.",
        "luhn_valid(number) raises ValueError for non-string, empty, or "
        "non-ASCII digit input; it sums digits right to left, doubles digits "
        "at odd index positions and subtracts 9 when over 9, returning True "
        "iff the total mod 10 is 0 and False otherwise.",
    ],
    "H11_split_evenly": [
        "split_evenly(items, groups) raises ValueError unless items is a list "
        "or tuple and groups is an int >= 1 (not a bool); it returns exactly "
        "groups new lists preserving original item order, with the first "
        "len(items) % groups lists getting one extra item, without mutating "
        "the input; empty items yield empty lists.",
        "For split_evenly, non-list/tuple items or groups that is not a "
        "positive int (bools rejected) raises ValueError; results are ordered "
        "lists partitioned into exactly groups balanced chunks, first chunks "
        "receive any remainder extra item, input unchanged; when groups "
        "exceeds len(items) remaining groups are empty lists.",
        "split_evenly takes a list or tuple items and positive integer groups "
        "(not bools) otherwise ValueError; it partitions preserving order into "
        "groups lists, distributing one extra item to the first remainder "
        "lists, never mutates items, and returns empty lists for empty input "
        "or more groups than items.",
    ],
    "H12_edit_distance": [
        "edit_distance(a, b) raises ValueError if either input is not a "
        "string; it returns as an int the minimum number of single-character "
        "insertions, deletions, or substitutions required to transform a into "
        "b, giving 0 for equal strings, the other length when one is empty, "
        "and symmetric results distance(a, b) == distance(b, a).",
        "For edit_distance, invalid non-str arguments raise ValueError; the "
        "result is the shortest edit distance (an integer) using insertions, "
        "deletions and substitutions, identical strings have distance 0, "
        "empty vs non-empty returns its length, and distance(a, b) == "
        "distance(b, a).",
        "edit_distance validates both arguments are strings else ValueError; "
        "it computes the minimum integer count of character insertions, "
        "deletions, and replacements that convert a to b, returns 0 for same "
        "strings, handles empty strings and preserves symmetry.",
    ],
}

from design_heldout_more_a import PARAPHRASES as _MORE_A_PARAPHRASES  # noqa: E402
from design_heldout_more_b import PARAPHRASES as _MORE_B_PARAPHRASES  # noqa: E402
from design_heldout_more_c import PARAPHRASES as _MORE_C_PARAPHRASES  # noqa: E402
from design_heldout_more_d import PARAPHRASES as _MORE_D_PARAPHRASES  # noqa: E402

PARAPHRASES.update(_MORE_A_PARAPHRASES)
PARAPHRASES.update(_MORE_B_PARAPHRASES)
PARAPHRASES.update(_MORE_C_PARAPHRASES)
PARAPHRASES.update(_MORE_D_PARAPHRASES)


def paraphrase_controls() -> list[dict]:
    out: list[dict] = []
    cases = {c["id"]: c for c in dh.discover_cases()}
    for cid, variants in PARAPHRASES.items():
        case = cases[cid]
        for idx, stmt in enumerate(variants, 1):
            out.append({
                "id": f"{cid}:paraphrase:{idx}",
                "case_id": cid,
                "kind": "valid_paraphrase",
                "expected": "pass_strict_rubric",
                "statement": stmt,
                "case": case,
            })
    return out


def _set_encoding_variant(contract: dict) -> dict:
    for exp in contract.get("exports") or []:
        if not isinstance(exp, dict):
            continue
        if str(exp.get("value_kind") or "").lower() == "set" \
                and isinstance(exp.get("value"), list):
            exp["value"] = {str(member): None for member in exp["value"]}
    return contract


def _raises_phrasing_variant(contract: dict) -> dict:
    for exp in contract.get("exports") or []:
        raises = exp.get("raises")
        if isinstance(raises, list) and raises:
            out = []
            for entry in raises:
                text = str(entry)
                head = text.split(":", 1)[0].strip()
                tail = text.split(":", 1)[1].strip() if ":" in text else ""
                out.append(f"{head} when {tail}" if tail else head)
            exp["raises"] = out
    return contract


def contract_positive_variants() -> list[dict]:
    out: list[dict] = []
    for case in dh.discover_cases():
        base = dh.reference_contract(case)
        out.append({"id": f"{case['id']}:ref", "case_id": case["id"],
                    "kind": "valid_contract", "expected": "pass_strict_rubric",
                    "contract": copy.deepcopy(base), "case": case})
        alt = _raises_phrasing_variant(_set_encoding_variant(
            copy.deepcopy(base)))
        alt.setdefault("exports", []).append({
            "module": "builtins", "symbol": "ValueError",
            "kind": "exception", "parameters": {}, "returns": "",
            "behavior": ["documented built-in validation failure"],
            "when": "documented invalid input", "bases": ["Exception"],
            "testability": "in-memory error",
        })
        out.append({"id": f"{case['id']}:alt_representation",
                    "case_id": case["id"],
                    "kind": "valid_contract", "expected": "pass_strict_rubric",
                    "contract": alt, "case": case})
    return out


def contract_negative_controls() -> list[dict]:
    out: list[dict] = []
    for case in dh.discover_cases():
        base = dh.reference_contract(case)
        cid = case["id"]

        def add(label: str, mutator) -> None:
            cand = copy.deepcopy(base)
            mutator(cand)
            out.append({"id": f"{cid}:{label}", "case_id": cid,
                        "kind": "invalid_contract",
                        "expected": "rubric_fail_contract",
                        "contract": cand, "case": case})

        add("empty_testability", lambda c: c.__setitem__("testability", []))
        add("missing_export",
            lambda c: c["exports"].pop())
        add("extra_public_callable", lambda c: c["exports"].append({
            "module": c["exports"][0].get("module"),
            "symbol": "undeclared_extra_helper", "kind": "function",
            "signature": "undeclared_extra_helper()", "parameters": {},
            "returns": "None", "raises": [], "behavior": ["extra"],
            "contract_refs": ["R1"], "testability": "pure in-memory"}))

        def bad_sig(c):
            exp = c["exports"][0]
            sig = str(exp.get("signature") or "fn()")
            close = sig.rfind(")")
            if close > 0:
                exp["signature"] = sig[:close] + ", extra=1" + sig[close:]
            else:
                exp["signature"] = sig + "(extra=1)"

        add("wrong_signature", bad_sig)

        def drop_param(c):
            for exp in c["exports"]:
                params = exp.get("parameters") or {}
                if exp.get("signature") and params:
                    params.pop(next(iter(params)))
                    return

        add("missing_parameter_purpose", drop_param)

        if any("value" in exp for exp in base.get("exports") or []):
            def bad_constant(c):
                for exp in c["exports"]:
                    if "value" in exp:
                        val = exp["value"]
                        if isinstance(val, list) and val:
                            exp["value"] = list(val) + ["wrong_extra"]
                        else:
                            exp["value"] = "__wrong__"
                        return

            add("wrong_constant_value", bad_constant)

        if any("value_kind" in exp for exp in base.get("exports") or []):
            def bad_constant_kind(c):
                for exp in c["exports"]:
                    if "value" in exp and "value_kind" in exp:
                        exp["value_kind"] = (
                            "tuple" if exp.get("value_kind") == "set" else "set")
                        if exp.get("value_kind") == "set" \
                                and isinstance(exp.get("value"), list):
                            exp["value"] = list(reversed(exp["value"]))
                        return

            add("wrong_constant_kind", bad_constant_kind)

        if any(exp.get("raises") for exp in base.get("exports") or []):
            def drop_raises(c):
                for exp in c["exports"]:
                    if exp.get("raises"):
                        exp["raises"] = []
                        return

            add("missing_declared_raises", drop_raises)

        def vague_behavior(c):
            for exp in c["exports"]:
                if exp.get("behavior"):
                    exp["behavior"] = ["performs an unspecified operation"]
                if str(exp.get("returns") or "").strip():
                    exp["returns"] = "unspecified result"

        add("vague_behavior", vague_behavior)
    return out


def keyword_false_positive_controls() -> list[tuple[str, str]]:
    return [
        ("int", "The interval is merged into a result"),
        ("str", "strip leading characters"),
        ("0", "the value is 1000"),
        ("none", "a nonempty collection"),
        ("bool", "a booleans field"),
        ("max_len", "max_length_limit"),
    ]


def expected_outcome_for(control: dict) -> str:
    kind = control.get("kind")
    if kind in ("valid_paraphrase", "valid_contract"):
        return "pass_strict_rubric"
    if kind == "invalid_contract":
        return "rubric_fail_contract"
    return "unknown"
