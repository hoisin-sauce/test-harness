"""Capability bench: real-model test generation on the gold white-box invariants,
and a mutant-strategy comparison (self vs source-grounded vs AST mutants).

Part 1: for each gold invariant (store/invalidate, retry/backoff, dedupe/ranking)
the local model generates tests, which are then graded against OUR hand-written
mutant sets - the ground truth - plus target coverage.

Part 2: for the dedupe invariant, mutants come from three strategies:
  self       model-authored from the normal prompt (no source)
  grounded   model-authored with the target module source in the prompt
  ast        automatic AST mutations of the real module (always applicable)
Each stream is graded by how many mutants the GOLD tests and the REAL model
tests catch.

Run through gpuq only. Writes adaptive_plan_probe/invariant_capability_bench.json.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
OUT_DIR = BUILDCHAIN / "adaptive_plan_probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TOOLS = ROOT / "tools"
MODEL_ROOT = ROOT / "models" / "qwen4-35b-a3b-iq2xxs"
WS_ROOT = BUILDCHAIN / "invariant_gold_ws"
OUT_PATH = Path(os.environ.get("CAP_BENCH_OUT") or
                (OUT_DIR / "invariant_capability_bench.json"))

os.environ.update({
    "HARNESS_EXE": str(BUILDCHAIN / "build-hip-kvc-opt" / "bin" / "llama-server.exe"),
    "HARNESS_PROFILE": "throughput",
    "HARNESS_KV_UNIFIED": "1",
    "HARNESS_KV": "q8_0",
    "HARNESS_CTK": "q8_0",
    "HARNESS_CTV": "q5_1",
    "GGML_KVC_ATTN": "1",
    "HARNESS_MTP": "1",
    "HARNESS_DRAFT_N": "6",
    "HARNESS_BACKEND_SAMPLING": "0",
    "HARNESS_REQUEST_QUEUE": "1",
    "HARNESS_BLOCK_TABLE": "0",
    "HARNESS_LIVE_EVICT_PAGES": "0",
    "HARNESS_NP": "10",
    "HARNESS_B": "16384",
    "HARNESS_WARMUP": "0",
    "LLAMA_MTP_SHARE_COMPUTE": "1",
    "HARNESS_EXEC_PORT": "8094",
    "HARNESS_SERVER_ARGS": (
        "-lv 4 --ctx-checkpoints 0 --spec-draft-type-k q8_0 "
        "--spec-draft-type-v q5_1 --spec-draft-n-ubatch 64"
    ),
})

sys.path.insert(0, str(TOOLS))
import invariant_tests as it  # noqa: E402
import invariant_adversarial as adv  # noqa: E402
import invariant_selection as sel  # noqa: E402
import longscope_twoagent as ta  # noqa: E402

VARIANT = ("xxs_131k", ("UD-IQ2_XXS", "Qwen4-35B-A3B-UD-IQ2_XXS", 131072))
N_PREDICT = 2400
MAX_N_PREDICT = 4800
ONLY = [x.strip() for x in os.environ.get("CAP_BENCH_ONLY", "").split(",") if x.strip()]
REPEATS = max(1, int(os.environ.get("CAP_BENCH_REPEATS", "1")))
PLAN_FIRST = os.environ.get("CAP_BENCH_PLAN_FIRST", "0") == "1"
USE_CRITIC = os.environ.get("CAP_BENCH_CRITIC", "0") == "1"
MUT_REPAIR = max(0, int(os.environ.get("CAP_BENCH_MUT_REPAIR", "0")))
ADVERSARIAL = max(0, int(os.environ.get("CAP_BENCH_ADVERSARIAL", "0")))
ADV_PLAIN = os.environ.get("CAP_BENCH_ADV_PLAIN", "0") == "1"
ADV_REPAIR = max(0, int(os.environ.get("CAP_BENCH_ADV_REPAIR", "0")))
RETRY_PROMPT = os.environ.get("CAP_BENCH_RETRY_PROMPT", "0") == "1"
TESTS_PER = max(1, int(os.environ.get("CAP_BENCH_TESTS_PER", "2")))
BEST_OF_N = max(1, int(os.environ.get("CAP_BENCH_BEST_OF_N", "1")))
CRITIC_ROUNDS = max(1, int(os.environ.get("CAP_BENCH_CRITIC_ROUNDS", "1")))
SCENARIO = os.environ.get("CAP_BENCH_SCENARIO", "0") == "1"
TWO_STAGE_REPAIR = os.environ.get("CAP_BENCH_REPAIR_TWO_STAGE", "0") == "1"
CLAUSE_SPLIT = os.environ.get("CAP_BENCH_CLAUSE_SPLIT", "0") == "1"
EXEMPLAR = os.environ.get("CAP_BENCH_EXEMPLAR", "0") == "1"
SCORE_THRESHOLD = 1.0 if os.environ.get("CAP_BENCH_STRICT_SCORE", "0") == "1" else 0.5
# explicit clause splits for the multi-clause gold invariant
CLAUSE_OVERRIDES = {
    "retry": [
        "retries only retryable statuses (429/5xx) and uses the backoff sequence "
        "clamped to the last delay",
        "a successful response returns the first success",
        "a 4xx response raises SourceError immediately without retrying",
        "after the last attempt a SourceError is raised",
    ],
    "store": [
        "invalidate(prefix) deletes only rows whose stored source starts with the prefix",
        "leaves every other row intact, and returns the number of deleted rows",
        "prefix None clears all rows",
        "repeated calls are idempotent",
    ],
    "rank": [
        "dedupe keeps exactly one record per identity key (DOI beats arXiv beats "
        "normalised title)",
        "the highest SOURCE_RANK record wins, abstracts and author sets are merged",
        "output order is deterministic",
        "rank_records never emits duplicate identities",
    ],
}
START = time.time()


def progress(entry: dict) -> None:
    entry = {"t_s": round(time.time() - START, 1), **entry}
    print(json.dumps(entry, default=str), flush=True)


def save(result: dict) -> None:
    OUT_PATH.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")


GPUQ = Path(os.environ.get("GPUQ_BIN", r"Z:\gpu-schedule\bin\gpuq.cmd"))


def port_in_use(port: int) -> bool:
    """True if something is already listening on 127.0.0.1:port."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    try:
        return s.connect_ex(("127.0.0.1", int(port))) == 0
    finally:
        s.close()


def stop_runtime(rt) -> None:
    """Stop the runtime and make sure its child server processes really die."""
    pids = []
    for attr in ("exec_proc", "plan_proc"):
        p = getattr(rt, attr, None)
        if p is not None:
            pids.append(int(p.pid))
    try:
        rt.stop()
    except Exception as exc:  # pragma: no cover - defensive
        progress({"stage": "stop_error", "error": str(exc)[:200]})
    for pid in pids:
        try:
            r = subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                               capture_output=True, text=True, timeout=30)
            detail = ((r.stdout or "") + (r.stderr or "")).strip()[-160:]
        except Exception as exc:  # pragma: no cover
            detail = str(exc)[:160]
        progress({"stage": "stop_verify", "pid": pid, "detail": detail})


def gpuq_cmd(*args, timeout: int = 1800) -> bool:
    """Yield/acquire the GPU reservation of the surrounding gpuq job.

    Called only after the model server has stopped, so the GPU memory is
    actually released when the reservation is yielded.
    """
    if not os.environ.get("GPUQ_JOB_ID"):
        progress({"stage": "gpuq_skip", "cmd": list(args),
                  "reason": "not inside a gpuq job"})
        return False
    exe = str(GPUQ) if GPUQ.exists() else "gpuq"
    try:
        r = subprocess.run([exe, *args], capture_output=True, text=True,
                           timeout=timeout)
        ok = r.returncode == 0
        detail = ((r.stdout or "") + (r.stderr or "")).strip()[-300:]
    except Exception as exc:
        ok, detail = False, str(exc)[:300]
    progress({"stage": "gpuq", "cmd": list(args), "ok": ok, "detail": detail})
    return ok


def load_tests_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def chat_ext(chat_fn, msgs, n=N_PREDICT, max_n=MAX_N_PREDICT) -> dict:
    cap = n
    ext = []
    while True:
        res = chat_fn(msgs, cap)
        if res.get("finish_reason") == "length" and cap < max_n:
            cap = min(max_n, cap + 1600)
            ext.append(cap)
            continue
        res["budget_extensions"] = ext
        return res


# --------------------------------------------------------------------------
# AST mutants: always applicable, structurally valid Python
# --------------------------------------------------------------------------
def _ast_variants(src: str, scope: str | None = None) -> list[tuple[str, str]]:
    """Return (description, mutated_source) pairs from deterministic AST edits.

    ``scope`` restricts the search for mutation sites to that function.
    """
    base = ast.parse(src)
    out: list[tuple[str, str]] = []
    flip = {ast.Gt: ast.Lt, ast.Lt: ast.Gt, ast.GtE: ast.LtE, ast.LtE: ast.GtE,
            ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}

    def tree_root(tree):
        if scope is None:
            return tree
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and n.name == scope:
                return n
        return tree

    def first(tree, node_type):
        for n in ast.walk(tree_root(tree)):
            if isinstance(n, node_type):
                return n
        return None

    # 1. flip the first comparison
    tree = copy.deepcopy(base)
    cmp_node = first(tree, ast.Compare)
    if cmp_node is not None and cmp_node.ops and type(cmp_node.ops[0]) in flip:
        cmp_node.ops[0] = flip[type(cmp_node.ops[0])]()
        out.append(("flip first comparison", ast.unparse(tree)))
    # 2. negate the first if test
    tree = copy.deepcopy(base)
    if_node = first(tree, ast.If)
    if if_node is not None:
        if_node.test = ast.UnaryOp(op=ast.Not(), operand=if_node.test)
        out.append(("negate first if", ast.unparse(tree)))
    # 3. first return value -> None
    tree = copy.deepcopy(base)
    ret = first(tree, ast.Return)
    if ret is not None and ret.value is not None:
        ret.value = ast.Constant(value=None)
        out.append(("first return -> None", ast.unparse(tree)))
    # 4. drop the last statement of the first function with >= 2 statements
    tree = copy.deepcopy(base)
    for n in ast.walk(tree_root(tree)):
        if isinstance(n, ast.FunctionDef) and len(n.body) >= 2:
            n.body = n.body[:-1]
            out.append((f"drop last stmt of {n.name}", ast.unparse(tree)))
            break
    # 5. swap a binary operator (+ <-> -)
    tree = copy.deepcopy(base)
    b = first(tree, ast.BinOp)
    if b is not None and isinstance(b.op, (ast.Add, ast.Sub)):
        b.op = ast.Sub() if isinstance(b.op, ast.Add) else ast.Add()
        out.append(("swap binary operator", ast.unparse(tree)))
    # 6. first string constant loses its last character
    tree = copy.deepcopy(base)
    for n in ast.walk(tree_root(tree)):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 2:
            n.value = n.value[:-1]
            out.append((f"truncate string constant {n.value!r}", ast.unparse(tree)))
            break
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    name, (model_dir, stem, ctx) = VARIANT
    for key in ("HARNESS_CTX", "HARNESS_MODEL", "HARNESS_PLE"):
        os.environ.pop(key, None)
    os.environ["HARNESS_CTX"] = str(ctx)
    mdir = MODEL_ROOT / model_dir
    os.environ["HARNESS_MODEL"] = str(mdir / f"{stem}-00001-of-00002.gguf")
    os.environ["HARNESS_PLE"] = str(mdir / f"{stem}-00002-of-00002.gguf")

    m1 = load_tests_module("gold_basic", TOOLS / "test_invariant_tests.py")
    m2 = load_tests_module("gold_more", TOOLS / "test_invariant_gold.py")
    cases = [
        {"name": "store", "invariant": m1.GOLD_INVARIANT,
         "files": {"storepkg/__init__.py": "", "storepkg/store.py": m1.STORE_SRC},
         "mutations": m1.GOLD_WHITE_BOX_TEST["mutations"],
         "gold_tests": m1.GOLD_WHITE_BOX_TEST["tests"]},
        {"name": "retry", "invariant": m2.RETRY_INVARIANT,
         "files": {"netpkg/__init__.py": "", "netpkg/client.py": m2.CLIENT_SRC},
         "mutations": m2.RETRY_MUTATIONS,
         "gold_tests": [{"name": "gold_behavior", "kind": "positive",
                         "code": m2.RETRY_CODE_A},
                        {"name": "gold_matrix", "kind": "property",
                         "code": m2.RETRY_CODE_B}]},
        {"name": "rank", "invariant": m2.DEDUPE_INVARIANT,
         "files": {"rankpkg/__init__.py": "", "rankpkg/normalize.py": m2.NORMALIZE_SRC},
         "mutations": m2.DEDUPE_MUTATIONS,
         "gold_tests": [{"name": "gold_identity", "kind": "positive",
                         "code": m2.DEDUPE_CODE_A},
                        {"name": "gold_matrix", "kind": "property",
                         "code": m2.DEDUPE_CODE_B}]},
    ]
    result: dict = {"started_at": START, "variant": name, "cases": {}, "mutant_strategies": {}}
    save(result)

    rt = ta.SharedRuntime.from_env(log=OUT_DIR / "capability_bench_runtime")
    rt.slot_save_dir = OUT_DIR / "capability_bench_slots"
    rt.slot_save_dir.mkdir(parents=True, exist_ok=True)

    def chat_fn(msgs, n):
        return it.http_chat(rt.port, msgs, n, temperature=0.3, top_k=20, seed=0,
                            thinking=False)

    stopped = False
    try:
        t0 = time.time()
        if port_in_use(rt.port):
            raise RuntimeError(
                f"port {rt.port} is already in use by another server; refusing to "
                "start a second one on the same port")
        rt.start()
        progress({"stage": "loaded", "load_s": round(time.time() - t0, 2)})
        work_root = OUT_DIR / "capability_bench_work"
        work_root.mkdir(parents=True, exist_ok=True)

        # materialise the three gold workspaces
        for case in cases:
            ws = WS_ROOT / case["name"]
            for rel, text in case["files"].items():
                p = ws / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text, encoding="utf-8")
            case["ws"] = ws

        # ---- Phase G (GPU): all model generation ----
        if ONLY:
            cases = [c for c in cases if c["name"] in ONLY]
            result["only"] = ONLY
            result["repeats"] = REPEATS
            result["plan_first"] = PLAN_FIRST
            result["best_of_n"] = BEST_OF_N
            result["scenario"] = SCENARIO
            result["two_stage_repair"] = TWO_STAGE_REPAIR
            result["clause_split"] = CLAUSE_SPLIT
            result["exemplar"] = EXEMPLAR
            result["mut_repair"] = MUT_REPAIR
            result["adversarial"] = ADVERSARIAL
            result["adv_plain"] = ADV_PLAIN
            result["adv_repair"] = ADV_REPAIR
            result["retry_prompt"] = RETRY_PROMPT
            result["tests_per_invariant"] = TESTS_PER
            result["score_threshold"] = SCORE_THRESHOLD
        gens: dict[str, dict] = {}
        for case in cases:
            inv = it.normalize_invariants([case["invariant"]])[0]
            for sname, use_src in (("plain", False), ("grounded", True)):
                # All repeats x candidates in one wave: the server has enough
                # slots and the prompt prefix is shared.
                rep_ids = [dict(inv, id=f"{inv['id']}__r{rep}__n{k}")
                           for rep in range(REPEATS) for k in range(BEST_OF_N)]
                prompt_fn = None
                if SCENARIO:
                    import invariant_prompt_variants as pv
                    prompt_fn = (lambda i, w, k:
                                 pv.build_prompt_single_scenario(i, w, k))
                if RETRY_PROMPT and case["name"] == "retry" and prompt_fn is None:
                    import invariant_retry_prompt as rp
                    prompt_fn = (lambda i, w, k:
                                 rp.build_retry_prompt(i, w, k,
                                                       include_source=use_src,
                                                       include_exemplar=EXEMPLAR))
                repair_fn = None
                if TWO_STAGE_REPAIR:
                    import invariant_repair_think as rtk

                    def repair_fn(m, prev, fails, _rtk=rtk):
                        return _rtk.repair_two_stage(
                            chat_fn, m, prev, fails,
                            thinking_chat_fn=lambda mm, nn: it.http_chat(
                                rt.port, mm, nn, temperature=0.3, top_k=20,
                                seed=0, thinking=True),
                            grammar_fn=lambda mm, nn: it.http_chat(
                                rt.port, mm, nn, temperature=0.3, top_k=20,
                                seed=0, thinking=False, grammar=_rtk.JSON_GBNF),
                            thinking_budget=800, n_predict=N_PREDICT)
                if PLAN_FIRST:
                    import invariant_plan_first as pf
                    out = pf.generate_plan_first(
                        chat_fn, rep_ids, case["ws"], fanout=min(len(rep_ids), 8),
                        n_predict=N_PREDICT, max_n_predict=MAX_N_PREDICT)
                elif CLAUSE_SPLIT:
                    import invariant_clause_split as cs
                    out = {}
                    for rid_inv in rep_ids:
                        s_inv = dict(rid_inv)
                        if case["name"] in CLAUSE_OVERRIDES:
                            s_inv["clauses"] = CLAUSE_OVERRIDES[case["name"]]
                        rec = cs.generate_clause_records(
                            chat_fn, s_inv, case["ws"], n_predict=N_PREDICT,
                            max_n_predict=MAX_N_PREDICT, include_source=use_src,
                            include_exemplar=EXEMPLAR,
                            tests_per_invariant=TESTS_PER,
                            repair_rounds=1, repair_fn=repair_fn, prompt_fn=prompt_fn)
                        rec["invariant"] = dict(inv, id=rid_inv["id"])
                        out[rid_inv["id"]] = rec
                else:
                    out = it.generate_validated(
                        chat_fn, rep_ids, case["ws"], fanout=min(len(rep_ids), 8),
                        n_predict=N_PREDICT, max_n_predict=MAX_N_PREDICT,
                        tests_per_invariant=TESTS_PER,
                        include_source=use_src, repair_rounds=1,
                        include_exemplar=EXEMPLAR,
                        prompt_fn=prompt_fn, repair_fn=repair_fn,
                        work_root=work_root)
                for rep in range(REPEATS):
                    key_rep = f":r{rep}" if REPEATS > 1 else ""
                    recs = [out[f"{inv['id']}__r{rep}__n{k}"] for k in range(BEST_OF_N)]
                    for rec in recs:
                        rec["invariant"] = dict(rec["invariant"], id=inv["id"])
                    gens[f"{case['name']}:{sname}{key_rep}"] = {
                        "case": case, "inv": inv, "recs": recs}
                progress({"stage": "generated", "case": f"{case['name']}:{sname}",
                          "reps": REPEATS, "best_of_n": BEST_OF_N})

        if USE_CRITIC:
            import invariant_clause_critic as cc
            slots = [(g, rec) for g in gens.values() for rec in g["recs"]
                     if (rec.get("generation") or {}).get("tests")]
            items = [(g["inv"], rec["generation"]["tests"]) for g, rec in slots]
            with ThreadPoolExecutor(max_workers=min(len(items) or 1, 8)) as ex:
                repaired = list(ex.map(
                    lambda p: cc.critique_and_repair(chat_fn, p[0], p[1], rounds=CRITIC_ROUNDS),
                    items))
            for (g, rec), rep in zip(slots, repaired):
                rec["critic"] = rep["history"]
                rec["generation"]["tests"] = rep["tests"]
            progress({"stage": "critic_repair", "n": len(repaired),
                      "added": [len(r["tests"]) - len(i[1]) for r, i in zip(repaired, items)]})

        if MUT_REPAIR:
            import invariant_mutation_repair as mr
            slots = [(g, rec) for g in gens.values() for rec in g["recs"]
                     if (rec.get("generation") or {}).get("tests")]

            def _mutrep(p):
                g, rec = p
                return mr.mutation_guided_repair(
                    chat_fn, g["inv"], rec["generation"], g["case"]["ws"],
                    work_root, rounds=MUT_REPAIR, n_predict=N_PREDICT)

            with ThreadPoolExecutor(max_workers=min(len(slots) or 1, 8)) as ex:
                results = list(ex.map(_mutrep, slots))
            for (g, rec), rep in zip(slots, results):
                rec["generation"] = rep["generation"]
                rec["mutrep"] = rep["history"]
            progress({"stage": "mut_repair", "n": len(results),
                      "history": [r["history"] for r in results]})

        if ADVERSARIAL:
            slots = [(g, rec) for g in gens.values() for rec in g["recs"]
                     if (rec.get("generation") or {}).get("tests")]

            def _adv(p):
                g, rec = p
                return adv.generate_adversarial(
                    lambda msgs, n: chat_ext(chat_fn, msgs, n, MAX_N_PREDICT),
                    g["inv"], rec["generation"]["tests"], g["case"]["ws"],
                    include_source=not ADV_PLAIN, n_candidates=ADVERSARIAL,
                    n_predict=N_PREDICT)

            with ThreadPoolExecutor(max_workers=min(len(slots) or 1, 8)) as ex:
                adv_results = list(ex.map(_adv, slots))
            for (g, rec), cands in zip(slots, adv_results):
                rec["adversarial"] = cands
            progress({"stage": "adversarial_generated", "n_streams": len(slots),
                      "n_candidates": ADVERSARIAL,
                      "parsed": [sum(1 for c in r if c.get("parse") == "ok")
                                 for r in adv_results]})

        if ADV_REPAIR and ADVERSARIAL:
            import invariant_adversarial_repair as ar
            slots = [(g, rec) for g in gens.values() for rec in g["recs"]
                     if (rec.get("generation") or {}).get("tests")
                     and rec.get("adversarial")]

            def _advrep(p):
                g, rec = p
                targets = it.target_files(g["inv"], g["case"]["ws"])
                ref = (targets[0].read_text(encoding="utf-8", errors="replace")
                       if targets else "")
                cand = next((c for c in rec.get("adversarial") or []
                             if c.get("parse") == "ok"
                             and (c.get("source") or "").strip()
                             and (c.get("source") or "").strip() != ref.strip()), None)
                if cand is None:
                    return {"skipped": "no differing candidate"}
                return ar.adversarial_guided_repair(
                    lambda msgs, n: chat_ext(chat_fn, msgs, n, MAX_N_PREDICT),
                    g["inv"], rec["generation"], cand["source"],
                    cand.get("violation") or "", g["case"]["ws"], work_root,
                    rounds=ADV_REPAIR, n_predict=N_PREDICT)

            with ThreadPoolExecutor(max_workers=min(len(slots) or 1, 8)) as ex:
                rep_results = list(ex.map(_advrep, slots))
            for (g, rec), rep in zip(slots, rep_results):
                if rep.get("generation"):
                    rec["generation"] = rep["generation"]
                rec["adv_repair"] = rep.get("history") or (
                    [{"skipped": rep.get("skipped")}] if rep.get("skipped") else [])
            progress({"stage": "adversarial_repair", "n": len(rep_results),
                      "added": [r.get("n_added", 0) for r in rep_results],
                      "skipped": [bool(r.get("skipped")) for r in rep_results]})

        # ---- Part 2 streams: model streams on GPU, AST streams on CPU ----
        case = next((c for c in cases if c["name"] == "rank"), None)
        streams: dict[str, list] = {}
        if case is None:
            progress({"stage": "part2_skipped", "reason": "rank case not selected"})
            src_rel = src_text = ""
            inv = {}
        else:
            inv = it.normalize_invariants([case["invariant"]])[0]
            ws = case["ws"]
            src_rel = "rankpkg/normalize.py"
            src_text = (ws / src_rel).read_text(encoding="utf-8")
            res_self = chat_ext(chat_fn, it.build_generation_prompt(inv, ws, 2, include_source=False))
            streams["self"] = (it.parse_generation(res_self.get("content") or "") or {}).get("mutations") or []
            res_gr = chat_ext(chat_fn, it.build_generation_prompt(inv, ws, 2, include_source=True))
            streams["grounded"] = (it.parse_generation(res_gr.get("content") or "") or {}).get("mutations") or []
            streams["ast"] = [
                {"description": desc,
                 "edits": [{"path": src_rel, "find": src_text, "replace": mutated}]}
                for desc, mutated in _ast_variants(src_text)
            ]
            streams["ast_targeted"] = [
                {"description": desc,
                 "edits": [{"path": src_rel, "find": src_text, "replace": mutated}]}
                for desc, mutated in _ast_variants(src_text, scope="dedupe")
            ]

        # ---- Release the GPU before CPU-only validation ----
        stop_runtime(rt)
        stopped = True
        gpuq_cmd("yield")

        # ---- Phase V (CPU): grade every candidate, then select observably ----
        for key, item in gens.items():
            case, inv, recs = item["case"], item["inv"], item["recs"]
            entry: dict = {"best_of_n": len(recs), "candidates": []}
            best_idx, best_key = None, None
            gold_scores: list[float] = []
            for k, rec in enumerate(recs):
                gen = rec.get("generation")
                cand = {"index": k,
                        "n_tests": len((gen or {}).get("tests") or []),
                        "predicted_n": int(rec.get("predicted_n") or 0),
                        "repairs": rec.get("repairs") or [],
                        "critic": rec.get("critic")}
                if gen:
                    vg = it.validate_one(
                        {"invariant": inv,
                         "generation": {"tests": gen["tests"],
                                        "mutations": case["mutations"]}},
                        case["ws"], work_root, min_valid_mutants=1,
                        min_mutation_score=SCORE_THRESHOLD, coverage=True)
                    cand.update({
                        "verdict": vg["verdict"],
                        "score": vg["mutation_score"],
                        "coverage": (vg.get("coverage") or {}).get("ratio"),
                        "per_test_baseline": [bool((t.get("baseline") or {}).get("ok"))
                                              for t in vg["tests"]],
                        "gold_mutant_survivors": [
                            str(m.get("description") or "")
                            for m in vg["mutations"]
                            if m.get("valid") and not m.get("caught")],
                        "adv_repair": rec.get("adv_repair"),
                    })
                    gold_scores.append(float(vg["mutation_score"] or 0.0))
                    sk = sel.baseline_selection_key(vg)
                    if best_key is None or sk > best_key:
                        best_key, best_idx = sk, k
                entry["candidates"].append(cand)
            if best_idx is not None:
                best = entry["candidates"][best_idx]
                entry.update({
                    "selected": best_idx,
                    "verdict_vs_gold_mutants": best.get("verdict"),
                    "mutation_score_vs_gold_mutants": best.get("score"),
                    "coverage": best.get("coverage"),
                    "per_test_baseline": best.get("per_test_baseline"),
                    "repairs": best.get("repairs"),
                    "critic": best.get("critic"),
                    "gold_mutant_survivors": best.get("gold_mutant_survivors"),
                    "oracle_best_gold": max(gold_scores) if gold_scores else None,
                })
                entry["generated_tests"] = ((recs[best_idx].get("generation") or {})
                                            .get("tests") or [])
                if any(best.get("per_test_baseline") or []):
                    case.setdefault("real_tests", recs[best_idx]["generation"]["tests"])
            if ADVERSARIAL and best_idx is not None:
                sel_rec = recs[best_idx]
                gen_tests = (sel_rec.get("generation") or {}).get("tests") or []
                adv_rows = []
                for j, cand in enumerate(sel_rec.get("adversarial") or []):
                    row = {"index": j, "parse": cand.get("parse"),
                           "violation_claim": cand.get("violation"),
                           "predicted_n": cand.get("predicted_n"),
                           "source": cand.get("source") or ""}
                    if not row["source"]:
                        row["verdict"] = "unparsed"
                        row["survivor"] = False
                    else:
                        ev = adv.evaluate_adversarial(
                            inv, gen_tests, case["gold_tests"], case["ws"],
                            row["source"], work_root)
                        row.update(ev)
                    adv_rows.append(row)
                entry["adversarial"] = adv_rows
                progress({"stage": "adversarial_eval", "case": key,
                          "n": len(adv_rows),
                          "verdicts": [r.get("verdict") for r in adv_rows],
                          "survivors": sum(1 for r in adv_rows
                                           if r.get("survivor"))})
            result["cases"][key] = entry
            save(result)
            progress({"stage": "part1", "case": key,
                      "selected": entry.get("selected"),
                      "verdict": entry.get("verdict_vs_gold_mutants"),
                      "score": entry.get("mutation_score_vs_gold_mutants"),
                      "oracle_best": entry.get("oracle_best_gold")})

        for sname, muts in streams.items():
            entry = {"n_mutants": len(muts),
                     "n_unique": len({json.dumps(m.get("edits"), sort_keys=True)
                                      for m in muts})}
            for tname, tests in (
                    ("gold_tests", case["gold_tests"]),
                    ("real_tests", case.get("real_tests") or [])):
                if not tests:
                    entry[tname] = {"skipped": "no tests"}
                    continue
                rec = {"invariant": inv, "generation": {"tests": tests,
                                                        "mutations": muts}}
                vr = it.validate_one(rec, ws, work_root, min_valid_mutants=1,
                                     min_mutation_score=SCORE_THRESHOLD)
                entry[tname] = {"valid": vr["valid_mutants"],
                                "caught": vr["caught_mutants"],
                                "score": vr["mutation_score"]}
            result["mutant_strategies"][sname] = entry
            save(result)
            progress({"stage": "part2", "strategy": sname, **entry})

        result["finished_at"] = time.time()
        result["elapsed_s"] = round(time.time() - START, 1)
        save(result)
        progress({"stage": "all_done", "elapsed_s": result["elapsed_s"]})
        print("WROTE", OUT_PATH, flush=True)
    finally:
        if not stopped:
            stop_runtime(rt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
