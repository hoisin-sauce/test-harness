"""Benchmark template-echo early abort on recorded capped model outputs.

Replays recorded template-echo responses from existing agent logs through the
new streaming scanner / SSE consumer and compares:
  * old behaviour: full capped generation (predicted_n, full text length)
  * new behaviour: abort at the first complete template-only JSON object
    (template_echo_at_json), including estimated tokens/wall time saved.

Usage: python tools/bench_template_echo.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import longscope_twoagent as ta  # noqa: E402


def _template_only(obj) -> bool:
    return bool(ta._is_template_only_edits(obj))


def _scan_record(text: str) -> dict:
    i = text.find("{")
    if i < 0:
        return {"found": False}
    try:
        obj, end = json.JSONDecoder().raw_decode(text[i:])
    except Exception:
        return {"found": False}
    if not _template_only(obj):
        return {"found": False, "not_template": True}
    # feed in small chunks like SSE content pieces to exercise the scanner
    sc = ta._FirstJsonObjectScanner()
    consumed = 0
    # scanner starts with prefill "{", so feed text after the opening "{"
    rest = text[i + 1:]
    step = 16
    for off in range(0, len(rest), step):
        chunk = rest[off:off + step]
        consumed += len(chunk)
        if sc.feed(chunk):
            break
    return {"found": sc.found, "found_template": sc.found_template,
            "first_obj_chars": i + 1 + consumed,
            "first_obj_end": end, "total_chars": len(text),
            "consumed_fraction": round((i + 1 + consumed) / max(1, len(text)), 4)}


def _stream_replay(text: str) -> dict:
    """Exercise _post_stream_completion against fake SSE chunks of text."""
    payload = text[1:] if text.startswith("{") else text
    chunks = [payload[i:i + 24] for i in range(0, len(payload), 24)]
    lines = []
    for idx, ch in enumerate(chunks):
        rec = {"content": ch, "stop": False,
               "tokens_predicted": int((idx + 1) * 5),
               "tokens_evaluated": 2000}
        lines.append(("data: " + json.dumps(rec) + "\n").encode("utf-8"))
    lines.append(b'data: {"content":"","stop":true,"timings":{"prompt_n":2000,"predicted_n":9999}}\n')

    class FakeResp:
        def __init__(self):
            self.i = 0
            self.closed = False

        def readline(self):
            if self.i >= len(lines):
                return b""
            b = lines[self.i]
            self.i += 1
            return b

        def close(self):
            self.closed = True

    resp = FakeResp()
    old_urlopen = ta.urllib.request.urlopen
    ta.urllib.request.urlopen = lambda req, timeout=60: resp
    try:
        t0 = time.time()
        out = ta._post_stream_completion(
            9, {"prompt": "p{", "n_predict": 4000, "stream": True}, 30)
        wall = round(time.time() - t0, 4)
    finally:
        ta.urllib.request.urlopen = old_urlopen
    return {"early_stop_at_json": bool(out.get("early_stop_at_json")),
            "template_echo_at_json": bool(out.get("template_echo_at_json")),
            "lines_read": resp.i, "lines_total": len(lines),
            "closed": resp.closed, "content_chars": len(out.get("content") or ""),
            "timings": out.get("timings") or {}, "wall_s": wall}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "buildchain" / "template_echo_bench.json"))
    args = ap.parse_args()
    logs = sorted((ROOT / "buildchain").glob("**/*.agent_log.jsonl"))
    rows = []
    seen = set()
    for p in logs:
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except Exception:
                continue
            data = e.get("data") or {}
            timings = data.get("timings") if isinstance(data, dict) else {}
            pred = (timings or {}).get("predicted_n") if isinstance(timings, dict) else None
            if not isinstance(pred, (int, float)) or pred < 2400:
                continue
            text = str(e.get("text") or "")
            if not text.strip():
                continue
            key = (str(p), e.get("seq"), str(e.get("title")))
            if key in seen:
                continue
            seen.add(key)
            scan = _scan_record(text)
            if not scan.get("found_template"):
                continue
            tps = (timings or {}).get("predicted_per_second") or 80.0
            old_wall = round(float(pred) / max(1.0, float(tps)), 2)
            consumed_frac = scan["consumed_fraction"]
            est_tokens = round(float(pred) * consumed_frac)
            est_wall = round(old_wall * consumed_frac, 2)
            stream = _stream_replay(text)
            rows.append({
                "log": str(p.relative_to(ROOT)), "title": e.get("title"),
                "phase": e.get("phase"), "predicted_n": pred,
                "predicted_per_second": tps, "text_chars": len(text),
                "first_obj_chars": scan["first_obj_chars"],
                "consumed_fraction": consumed_frac,
                "est_tokens_new": est_tokens,
                "tokens_saved": int(pred) - est_tokens,
                "old_wall_s": old_wall, "est_wall_s": est_wall,
                "wall_saved_s": round(old_wall - est_wall, 2),
                "stream_replay": stream,
            })
    summary = {"entries": len(rows)}
    if rows:
        summary.update({
            "median_predicted_n": statistics.median(r["predicted_n"] for r in rows),
            "median_consumed_fraction": round(statistics.median(
                r["consumed_fraction"] for r in rows), 4),
            "mean_consumed_fraction": round(statistics.mean(
                r["consumed_fraction"] for r in rows), 4),
            "median_first_obj_chars": statistics.median(
                r["first_obj_chars"] for r in rows),
            "median_tokens_saved": statistics.median(
                r["tokens_saved"] for r in rows),
            "median_old_wall_s": statistics.median(r["old_wall_s"] for r in rows),
            "median_est_wall_s": statistics.median(r["est_wall_s"] for r in rows),
            "median_wall_saved_s": statistics.median(
                r["wall_saved_s"] for r in rows),
            "stream_replay_all_early_stop": all(
                r["stream_replay"]["early_stop_at_json"]
                and r["stream_replay"]["template_echo_at_json"]
                and r["stream_replay"]["closed"] for r in rows),
            "stream_replay_median_lines_read": statistics.median(
                r["stream_replay"]["lines_read"] for r in rows),
            "stream_replay_median_lines_total": statistics.median(
                r["stream_replay"]["lines_total"] for r in rows),
        })
    result = {"summary": summary, "rows": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
