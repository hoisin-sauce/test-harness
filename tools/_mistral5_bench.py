import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def post_json(port, path, body, timeout=600):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
        return r.status, json.loads(raw), round(time.time() - t0, 2)
    except urllib.error.HTTPError as e:
        return e.code, {"http_error_body": e.read().decode("utf-8", "replace")}, round(time.time() - t0, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--mode", choices=["chat", "raw"], default="chat")
    ap.add_argument("--prompt", default="What is 17*23? Reply with only the number.")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--min-p", type=float, default=0.005)
    ap.add_argument("--reasoning", default="low")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.mode == "raw":
        body = {
            "prompt": args.prompt,
            "n_predict": args.max_tokens,
            "temperature": args.temp,
            "top_k": args.top_k,
            "stream": False,
            "cache_prompt": False,
        }
        status, d, wall = post_json(args.port, "/completion", body)
        if status == 200:
            tm = d.get("timings") or {}
            print("RAW", "status", status, "wall", wall, "pred_n", tm.get("predicted_n"),
                  "pred_ms", round(tm.get("predicted_ms", 0), 1),
                  "tok_s", round(tm.get("predicted_per_second", 0) or 0, 2),
                  "prompt_n", tm.get("prompt_n"), "prompt_tok_s", round(tm.get("prompt_per_second", 0) or 0, 2),
                  "finish", d.get("stop_type"))
            txt = d.get("content") or ""
            print("CONTENT", repr(txt[:800]))
            if args.out:
                Path(args.out).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        else:
            print("RAW ERR", status, d)
        return 0

    body = {
        "model": "mistral5",
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temp,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "stream": False,
    }
    if args.reasoning:
        body["chat_template_kwargs"] = {"reasoning_effort": args.reasoning}
    status, d, wall = post_json(args.port, "/v1/chat/completions", body)
    if status == 200:
        ch = (d.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        tm = d.get("timings") or {}
        print("CHAT", "status", status, "wall", wall, "finish", ch.get("finish_reason"),
              "pred_n", tm.get("predicted_n"), "tok_s", round(tm.get("predicted_per_second", 0) or 0, 2),
              "prompt_n", tm.get("prompt_n"), "prompt_tok_s", round(tm.get("prompt_per_second", 0) or 0, 2))
        print("CONTENT_LEN", len(msg.get("content") or ""), "REASONING_LEN", len(msg.get("reasoning_content") or ""))
        print("CONTENT", repr((msg.get("content") or "")[:1000]))
        print("REASONING", repr((msg.get("reasoning_content") or "")[:600]))
        print("USAGE", d.get("usage"))
        if args.out:
            Path(args.out).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        print("CHAT ERR", status, d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
