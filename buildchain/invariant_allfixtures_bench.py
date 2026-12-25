"""All-fixture invariant-test generation benchmark.

Materialises ALL gold fixtures (G1-G14) into one combined workspace and runs
the kept generation pipeline (source grounding + API card + best-attempt repair
+ critic round) over every invariant in one parallel GPU wave, then grades
each generated suite against that fixture's hand-written gold mutants and
reports enforced / strict (score 1.0) rates.

Discovery-only (no GPU):
  python buildchain/invariant_allfixtures_bench.py --discover

GPU run through gpuq only. Output:
  buildchain/adaptive_plan_probe/invariant_allfixtures_bench.json
Env flags:
  CAP_ALLFIX_STREAMS=grounded,plain   (default grounded)
  CAP_ALLFIX_REPEATS=1
  CAP_ALLFIX_CRITIC=1
  CAP_ALLFIX_TESTS_PER=2
  CAP_ALLFIX_OUT=...
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
OUT_DIR = BUILDCHAIN / "adaptive_plan_probe"
TOOLS = ROOT / "tools"
MODEL_ROOT = ROOT / "models" / "qwen4-35b-a3b-iq2xxs"
WS_ROOT = BUILDCHAIN / "invariant_gold_ws" / "allfixtures"
OUT_PATH = Path(os.environ.get("CAP_ALLFIX_OUT") or
                 (OUT_DIR / "invariant_allfixtures_bench.json"))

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
import longscope_twoagent as ta  # noqa: E402

VARIANT = ("xxs_131k", ("UD-IQ2_XXS", "Qwen4-35B-A3B-UD-IQ2_XXS", 131072))
N_PREDICT = 2400
MAX_N_PREDICT = 4800
ONLY = [s.strip() for s in os.environ.get("CAP_ALLFIX_ONLY", "").split(",")
        if s.strip()]
STREAMS = [s.strip() for s in os.environ.get("CAP_ALLFIX_STREAMS", "grounded").split(",") if s.strip()]
REPEATS = max(1, int(os.environ.get("CAP_ALLFIX_REPEATS", "1")))
USE_CRITIC = os.environ.get("CAP_ALLFIX_CRITIC", "1") == "1"
CRITIC_VARIANT = os.environ.get("CAP_ALLFIX_CRITIC_VARIANT", "checklist")
OBLIGATIONS = os.environ.get("CAP_ALLFIX_OBLIGATIONS", "0") == "1"
MAX_TESTS = max(1, int(os.environ.get("CAP_ALLFIX_MAX_TESTS", "5")))
REPAIR_PARTIAL = os.environ.get("CAP_ALLFIX_REPAIR_PARTIAL", "0") == "1"
SMUT_REPAIR = max(0, int(os.environ.get("CAP_ALLFIX_SMUT_REPAIR", "0")))
SMUT_MAX_MUTANTS = max(1, int(os.environ.get("CAP_ALLFIX_SMUT_MAX_MUTANTS", "20")))
GAP_REPAIR = max(0, int(os.environ.get("CAP_ALLFIX_GAP_REPAIR", "0")))
SYNTH_REF = os.environ.get("CAP_ALLFIX_SYNTH_REF", "0") == "1"
SYNTH_PLAIN = os.environ.get("CAP_ALLFIX_SYNTH_PLAIN", "0") == "1"
BLIND_API_CARD = os.environ.get("CAP_ALLFIX_BLIND_API_CARD", "0") == "1"
TESTS_PER = max(1, int(os.environ.get("CAP_ALLFIX_TESTS_PER", "2")))
SCORE_THRESHOLD = float(os.environ.get("CAP_ALLFIX_THRESHOLD", "0.5"))
START = time.time()
PROGRESS = OUT_DIR / "invariant_allfixtures_progress.jsonl"


def progress(entry: dict) -> None:
    entry = {"t_s": round(time.time() - START, 1), **entry}
    line = json.dumps(entry)
    print(line, flush=True)
    try:
        with PROGRESS.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def save(result: dict) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1), encoding="utf-8")
    tmp.replace(OUT_PATH)


def port_in_use(port: int) -> bool:
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    try:
        return s.connect_ex(("127.0.0.1", int(port))) == 0
    finally:
        s.close()


def stop_runtime(rt) -> None:
    pids = []
    for attr in ("exec_proc", "plan_proc"):
        p = getattr(rt, attr, None)
        if p is not None:
            pids.append(int(p.pid))
    try:
        rt.stop()
    except Exception as exc:  # pragma: no cover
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
    job_id = os.environ.get("GPUQ_JOB_ID")
    if not job_id:
        progress({"stage": "gpuq_skip", "cmd": list(args)})
        return False
    try:
        r = subprocess.run(["Z:\\gpu-schedule\\bin\\gpuq.cmd", *args, job_id],
                           capture_output=True, text=True, timeout=timeout)
        detail = ((r.stdout or "") + (r.stderr or "")).strip()[-200:]
        progress({"stage": "gpuq", "cmd": list(args), "ok": r.returncode == 0,
                  "detail": detail})
        return r.returncode == 0
    except Exception as exc:  # pragma: no cover
        progress({"stage": "gpuq", "cmd": list(args), "ok": False,
                  "detail": str(exc)[:200]})
        return False


def salvage_suite(chat_fn, inv: dict, tests: list[dict], ws: Path,
                  work_root: Path, prompt_fn, *, n_predict: int = 2400,
                  max_n_predict: int = 4800, tests_per: int = 2,
                  max_failures: int = 4,
                  synthetic_source: bool = False) -> tuple[list[dict], dict]:
    """Normalize imports; repair baseline-failing tests one at a time.

    Monotonic admission: originally-passing tests are never removed; each
    failing test gets one single-test repair prompt (source + API card +
    exact failure tail) and is added only if the replacement passes baseline.
    Returns (admitted_tests, history).
    """
    tests = [dict(t, code=it.normalize_test_imports(str(t.get("code") or ""), inv, ws))
             for t in tests if isinstance(t, dict)]
    chk = it._baseline_pass(ws, inv, tests, work_root)
    ok_flags = list(chk.get("ok") or [])
    tails = list(chk.get("tails") or [])
    passing = [t for i, t in enumerate(tests)
               if i < len(ok_flags) and ok_flags[i]]
    failing = [(i, t, tails[i] if i < len(tails) else "")
               for i, t in enumerate(tests)
               if i >= len(ok_flags) or not ok_flags[i]]
    hist = {"status": "all_ok" if not failing else "partial",
            "before_passing": len(passing), "before_total": len(tests),
            "repaired": [], "rejected": []}
    if not failing:
        return tests, hist
    base_msgs = (prompt_fn(inv, ws, tests_per) if prompt_fn
                 else it.build_generation_prompt(inv, ws, tests_per))
    seen_codes = {str(t.get("code") or "").strip() for t in passing}
    for idx, ftest, tail in failing[:max_failures]:
        name = str(ftest.get("name") or f"test_{idx}")
        code = str(ftest.get("code") or "")
        msgs = list(base_msgs) + [
            {"role": "assistant",
             "content": json.dumps({"tests": [ftest], "mutations": []})},
            {"role": "user",
             "content": (
                 "ONE generated test failed on the untouched workspace. Fix ONLY "
                 "this test so it passes baseline while still checking the "
                 "invariant; "
                 + ("use only names/behaviors required by the invariant/target/"
                    "covers (synthetic helper details may differ on the real "
                    "target module) and never invent a non-existent attribute. "
                    if synthetic_source else
                    "use only exact names/attributes shown in the source/API "
                    "card and never invent a non-existent attribute. ")
                 + 'Reply with ONLY JSON {"tests": [{"name": "test_...", '
                 '"kind": "positive|negative|property", "code": "def test_...(): ..."}]}'
                 f"\n\nTEST {name}:\n```python\n{code}\n```\n"
                 f"PYTEST OUTPUT:\n{(tail or '(no output)')[:2500]}")},
        ]
        cap = int(n_predict)
        try:
            while True:
                res = chat_fn(msgs, cap)
                if res.get("finish_reason") == "length" and cap < max_n_predict:
                    cap = min(max_n_predict, cap + 1600)
                    continue
                break
            parsed = it.parse_generation(res.get("content") or "")
        except Exception as exc:  # pragma: no cover
            hist["rejected"].append({"name": name, "reason": "error",
                                     "error": str(exc)[:160]})
            continue
        if not parsed:
            hist["rejected"].append({"name": name, "reason": "unparsed"})
            continue
        cands = [dict(t, code=it.normalize_test_imports(str(t.get("code") or ""), inv, ws))
                 for t in parsed.get("tests") or [] if isinstance(t, dict)]
        if not cands:
            hist["rejected"].append({"name": name, "reason": "no_candidates"})
            continue
        cchk = it._baseline_pass(ws, inv, cands, work_root)
        accepted_here = []
        for j, ct in enumerate(cands):
            if j < len(cchk.get("ok") or []) and cchk["ok"][j]:
                norm = str(ct.get("code") or "").strip()
                if norm in seen_codes:
                    continue
                seen_codes.add(norm)
                accepted_here.append(ct)
        if accepted_here:
            passing.extend(accepted_here)
            hist["repaired"].append(
                {"name": name, "accepted": len(accepted_here),
                 "replacement_names": [t.get("name") for t in accepted_here]})
        else:
            hist["rejected"].append({"name": name, "reason": "no_passing_replacement"})
    hist["after_passing"] = len(passing)
    hist["after_total"] = len(passing)
    hist["status"] = ("repaired" if hist["repaired"] else "kept_original")
    return passing, hist


def grade_item(item, gold_bank: dict, work_root: Path, threshold: float):
    """Grade one (key, {case,inv,rec}) item against its gold mutants (CPU)."""
    key, pack = item
    case, inv, rec = pack["case"], pack["inv"], pack["rec"]
    gen = rec.get("generation")
    entry = {"id": case["id"], "n_tests": len((gen or {}).get("tests") or []),
             "repairs": rec.get("repairs") or [],
             "critic": rec.get("critic"),
             "salvage": rec.get("salvage"),
             "smut": rec.get("smut"),
             "smut_added": rec.get("smut_added"),
             "gap_repair": rec.get("gap_repair"),
             "gap_remaining": rec.get("gap_remaining"),
             "synthetic_reference": rec.get("synthetic_reference"),
             "synthetic_critique": rec.get("synthetic_critique"),
             "synthetic_impl": rec.get("synthetic_impl"),
             "blind_mode": rec.get("blind_mode"),
             "predicted_n": int(rec.get("predicted_n") or 0)}
    if gen:
        val_id = "".join(ch if ch.isalnum() else "_" for ch in key)
        vg = it.validate_one(
            {"invariant": dict(inv, id=val_id),
             "generation": {"tests": gen["tests"],
                            "mutations": gold_bank[case["id"]]["mutations"]}},
            case["ws"], work_root, min_valid_mutants=1,
            min_mutation_score=threshold, coverage=True)
        entry.update({
            "verdict": vg["verdict"],
            "mutation_score": vg["mutation_score"],
            "coverage": (vg.get("coverage") or {}).get("ratio"),
            "per_test_baseline": [bool((t.get("baseline") or {}).get("ok"))
                                  for t in vg["tests"]],
            "n_valid_mutants": vg["valid_mutants"],
            "n_caught_mutants": vg["caught_mutants"],
            "gold_mutant_survivors": [
                str(m.get("description") or "")
                for m in vg["mutations"]
                if m.get("valid") and not m.get("caught")],
            "generated_tests": gen["tests"],
        })
    else:
        entry.update({"verdict": "no_test", "mutation_score": None,
                      "coverage": None, "per_test_baseline": [],
                      "n_valid_mutants": 0, "n_caught_mutants": 0,
                      "gold_mutant_survivors": [], "generated_tests": []})
    return key, entry


def _summarize_result(result: dict) -> dict:
    verdicts: dict[str, int] = {}
    scores = []
    strict = 0
    enforced = 0
    for entry in result["cases"].values():
        v = entry.get("verdict") or "invalid"
        verdicts[v] = verdicts.get(v, 0) + 1
        sc = entry.get("mutation_score")
        if isinstance(sc, (int, float)):
            scores.append(sc)
        if v == "enforced":
            enforced += 1
            if sc == 1.0:
                strict += 1
    return {
        "n": len(result["cases"]), "verdicts": verdicts,
        "enforced": enforced, "strict": strict,
        "mean_mutation_score": round(sum(scores) / len(scores), 3) if scores else None,
    }


def load_module(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


PREFERRED_SRC = {"RETRY": "CLIENT_SRC", "DEDUPE": "NORMALIZE_SRC"}


def _case_from_prefix(prefix: str, inv: dict, attrs: dict, module_name: str) -> dict | None:
    preferred = PREFERRED_SRC.get(prefix)
    src = attrs.get(preferred) if preferred else None
    if not isinstance(src, str):
        # fall back to the first *_SRC in the module
        for k, v in attrs.items():
            if isinstance(v, str) and k.endswith("_SRC"):
                src = v
                break
    if not isinstance(src, str):
        return None
    tests = []
    for k in sorted(attrs):
        if k.startswith(prefix + "_CODE") and isinstance(attrs[k], str):
            tests.append({"name": k.lower(), "kind": "positive", "code": attrs[k]})
    mut_key = prefix + "_MUTATIONS"
    mutations = attrs.get(mut_key) if isinstance(attrs.get(mut_key), list) else []
    target = str(inv.get("target") or "")
    mod = target.split(":")[0].strip()
    rel = mod.replace(".", "/") + ".py"
    pkg = rel.split("/")[0]
    return {
        "id": inv.get("id") or prefix,
        "name": str(inv.get("id") or prefix).lower(),
        "invariant": inv,
        "src": src,
        "files": {f"{pkg}/__init__.py": "", rel: src},
        "rel": rel,
        "tests": tests,
        "mutations": mutations,
        "module": module_name,
    }


def discover_cases() -> list[dict]:
    cases: list[dict] = []
    m0 = load_module("allfix_tests", TOOLS / "test_invariant_tests.py")
    inv = getattr(m0, "GOLD_INVARIANT", None)
    src = getattr(m0, "STORE_SRC", None)
    gwb = getattr(m0, "GOLD_WHITE_BOX_TEST", {}) or {}
    if isinstance(inv, dict) and isinstance(src, str):
        cases.append({
            "id": inv.get("id") or "G1", "name": "g1",
            "invariant": inv, "src": src,
            "files": {"storepkg/__init__.py": "", "storepkg/store.py": src},
            "rel": "storepkg/store.py",
            "tests": list(gwb.get("tests") or []),
            "mutations": list(gwb.get("mutations") or []),
            "module": "test_invariant_tests.py",
        })
    for path in sorted(TOOLS.glob("test_invariant_gold*.py")):
        m = load_module("allfix_" + path.stem, path)
        attrs = vars(m)
        invs = [(k, v) for k, v in attrs.items()
                if isinstance(v, dict) and "statement" in v and "target" in v]
        for inv_key, inv in invs:
            prefix = inv_key[:-len("_INVARIANT")] if inv_key.endswith("_INVARIANT") else inv_key
            case = _case_from_prefix(prefix, inv, attrs, path.name)
            if case:
                cases.append(case)
    return cases


def materialise(cases: list[dict]) -> None:
    shutil.rmtree(WS_ROOT, ignore_errors=True)
    WS_ROOT.mkdir(parents=True, exist_ok=True)
    for case in cases:
        ws = WS_ROOT / case["id"]
        for rel, text in case["files"].items():
            p = ws / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        for pyc in ws.glob("**/__pycache__"):
            shutil.rmtree(pyc, ignore_errors=True)
        case["ws"] = ws


def main() -> int:
    cases = discover_cases()
    if "--discover" in sys.argv:
        import invariant_clause_split as cs
        import invariant_obligations as ob
        for c in cases:
            inv = it.normalize_invariants([c["invariant"]])[0]
            n_clauses = len(cs.split_clauses(inv))
            n_oblig = len(ob.extract_obligations(inv, c["ws"])) if c.get("ws") else 0
            print(f"{c['id']:>4} {c['module']:<24} target={c['invariant'].get('target')} "
                  f"rel={c['rel']} tests={len(c['tests'])} muts={len(c['mutations'])} "
                  f"clauses={n_clauses} obligations={n_oblig}")
        print(f"TOTAL cases={len(cases)} with_tests={sum(1 for c in cases if c['tests'])} "
              f"with_mutations={sum(1 for c in cases if c['mutations'])}")
        return 0

    if "--selftest" in sys.argv:
        materialise(cases)
        root = OUT_DIR / "allfix_selftest_work"
        root.mkdir(parents=True, exist_ok=True)

        def one(c):
            inv = it.normalize_invariants([c["invariant"]])[0]
            vg = it.validate_one(
                {"invariant": inv,
                 "generation": {"tests": c["tests"],
                                "mutations": c["mutations"]}},
                c["ws"], root, min_valid_mutants=1,
                min_mutation_score=SCORE_THRESHOLD)
            return (c["id"], vg["verdict"], vg["mutation_score"],
                    vg["valid_mutants"], vg["caught_mutants"])

        with ThreadPoolExecutor(max_workers=8) as ex:
            rows = list(ex.map(one, cases))
        for row in sorted(rows):
            print(row)
        ok = all(r[1] == "enforced" and r[2] == 1.0 for r in rows)
        print(f"SELFTEST fixtures={len(rows)} all_enforced_strict={ok}")
        return 0 if ok else 1

    if "--grade-only" in sys.argv:
        gi = sys.argv.index("--grade-only")
        path = Path(sys.argv[gi + 1]) if gi + 1 < len(sys.argv) else OUT_PATH
        data = json.loads(path.read_text(encoding="utf-8"))
        raw = data.get("raw_generation") or {}
        materialise(cases)
        gold_bank = {c["id"]: {"mutations": c["mutations"], "tests": c["tests"]}
                     for c in cases}
        work_root = OUT_DIR / "allfix_work"
        work_root.mkdir(parents=True, exist_ok=True)
        items = {}
        for key, r in raw.items():
            cid = r.get("cid") or (key.split(":")[1] if ":" in key else key)
            c = next((x for x in cases if x["id"] == cid), None)
            if c is None:
                continue
            inv = it.normalize_invariants([c["invariant"]])[0]
            items[key] = (key, {"case": c, "inv": inv, "rec": r.get("rec") or {}})
        data["cases"] = {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(grade_item, item, gold_bank, work_root,
                              float(data.get("threshold", SCORE_THRESHOLD))): key
                    for key, item in items.items()}
            for fut in as_completed(futs):
                key = futs[fut]
                try:
                    key, entry = fut.result()
                except Exception as exc:
                    entry = {"id": key.split(":")[1] if ":" in key else key,
                             "verdict": "grade_error",
                             "error": str(exc)[:300], "mutation_score": None,
                             "gold_mutant_survivors": [], "generated_tests": []}
                data["cases"][key] = entry
                path.write_text(json.dumps(data, indent=1), encoding="utf-8")
                progress({"stage": "grade_only", "case": key,
                          "verdict": entry.get("verdict"),
                          "score": entry.get("mutation_score")})
        data["summary"] = _summarize_result(data)
        data["finished_at"] = time.time()
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        print("SUMMARY", json.dumps(data["summary"], sort_keys=True))
        return 0

    name, (model_dir, stem, ctx) = VARIANT
    for key in ("HARNESS_CTX", "HARNESS_MODEL", "HARNESS_PLE"):
        os.environ.pop(key, None)
    os.environ["HARNESS_CTX"] = str(ctx)
    mdir = MODEL_ROOT / model_dir
    os.environ["HARNESS_MODEL"] = str(mdir / f"{stem}-00001-of-00002.gguf")
    os.environ["HARNESS_PLE"] = str(mdir / f"{stem}-00002-of-00002.gguf")

    materialise(cases)
    gold_bank = {c["id"]: {"mutations": c["mutations"], "tests": c["tests"]}
                 for c in cases}
    public_cases = [{k: v for k, v in c.items() if k not in ("tests", "mutations")}
                    for c in cases]
    if ONLY:
        public_cases = [c for c in public_cases if c["id"] in ONLY]
        if not public_cases:
            raise RuntimeError(f"CAP_ALLFIX_ONLY matched no fixtures: {ONLY}")
    result: dict = {"started_at": START, "variant": name, "cases": {},
                    "streams": STREAMS, "repeats": REPEATS, "critic": USE_CRITIC,
                    "critic_variant": CRITIC_VARIANT,
                    "obligations": OBLIGATIONS,
                    "repair_partial": REPAIR_PARTIAL,
                    "smut_repair": SMUT_REPAIR,
                    "gap_repair": GAP_REPAIR,
                    "synthetic_reference": SYNTH_REF,
                    "synthetic_plain": SYNTH_PLAIN,
                    "max_tests": MAX_TESTS,
                    "tests_per_invariant": TESTS_PER, "threshold": SCORE_THRESHOLD}
    save(result)

    rt = ta.SharedRuntime.from_env(log=OUT_DIR / "allfix_runtime")
    rt.slot_save_dir = OUT_DIR / "allfix_slots"
    rt.slot_save_dir.mkdir(parents=True, exist_ok=True)

    def chat_fn(msgs, n):
        return it.http_chat(rt.port, msgs, n, temperature=0.3, top_k=20, seed=0,
                            thinking=False)

    stopped = False
    try:
        t0 = time.time()
        if port_in_use(rt.port):
            raise RuntimeError(f"port {rt.port} already in use; refusing to start")
        rt.start()
        progress({"stage": "loaded", "load_s": round(time.time() - t0, 2)})
        work_root = OUT_DIR / "allfix_work"
        work_root.mkdir(parents=True, exist_ok=True)

        norm_inv = {c["id"]: it.normalize_invariants([c["invariant"]])[0]
                    for c in public_cases}
        split_ids = {x.strip() for x in
                     os.environ.get("CAP_ALLFIX_CLAUSE_SPLIT_IDS", "").split(",")
                     if x.strip()}
        gens: dict[str, dict] = {}
        result["raw_generation"] = {}
        for stream_name in STREAMS:
            use_src = stream_name == "grounded"
            for rep in range(REPEATS):
                def gen_one(c, _rep=rep, _use_src=use_src):
                    wid = f"{c['id']}__r{_rep}" if REPEATS > 1 else c["id"]
                    inv = dict(norm_inv[c["id"]], id=wid)
                    c_work = work_root / c["id"]
                    c_work.mkdir(parents=True, exist_ok=True)
                    blind = not _use_src
                    workspace = c["ws"]
                    prompt_fn = None
                    local_tests = TESTS_PER
                    refined_ref = None
                    synth_fields: dict = {}
                    if blind or SYNTH_REF:
                        import invariant_synthetic_reference as sr
                        if blind:
                            bundle = sr.build_blind_bundle(
                                chat_fn, inv,
                                (c["ws"] if BLIND_API_CARD else None),
                                include_source=False,
                                include_api_card=BLIND_API_CARD,
                                n_spec=1500, n_code=3400)
                            refined_ref = bundle.get("reference")
                            impl_src = str(bundle.get("implementation_source") or "")
                            synth_fields["synthetic_reference"] = refined_ref
                            synth_fields["synthetic_critique"] = bundle.get(
                                "spec_critique") or {}
                            synth_fields["synthetic_impl"] = {
                                "chars": len(impl_src),
                                "ok": bool(bundle.get("implementation_ok")),
                                "errors": bundle.get("implementation_errors") or [],
                                "attempts": (bundle.get("implementation") or {}).get(
                                    "attempts") or [],
                                "critique": bundle.get(
                                    "implementation_critique") or {}}
                            synth_fields["synthetic_impl_chars"] = len(impl_src)
                            synth_fields["blind_mode"] = True
                            synth_fields["blind_api_card"] = bool(BLIND_API_CARD)
                            if not bundle.get("implementation_ok"):
                                return wid, c["id"], {
                                    **synth_fields, "generation": None,
                                    "repairs": [{"error": "synthetic implementation invalid: "
                                                 + "; ".join(bundle.get(
                                                     "implementation_errors") or [])[:220]}],
                                    "critic": None, "critic_added": 0,
                                    "error": "synthetic implementation invalid"}
                            target = str(inv.get("target") or "")
                            mod = target.split(":")[0].strip()
                            rel = (mod.replace(".", "/") + ".py") if mod else ""
                            s_ws = work_root / "synthetic_ws" / (
                                f"{c['id']}_r{_rep}" if REPEATS > 1 else c["id"])
                            shutil.rmtree(s_ws, ignore_errors=True)
                            if rel:
                                p = s_ws / rel
                                p.parent.mkdir(parents=True, exist_ok=True)
                                pkg = rel.split("/")[0]
                                (s_ws / pkg).mkdir(parents=True, exist_ok=True)
                                (s_ws / pkg / "__init__.py").write_text(
                                    "", encoding="utf-8")
                                p.write_text(impl_src, encoding="utf-8")
                            workspace = s_ws
                        else:
                            synth_src = not SYNTH_PLAIN
                            first = sr.generate_synthetic_reference(
                                chat_fn, inv, c["ws"],
                                include_source=synth_src,
                                include_api_card=True,
                                n_predict=2000)
                            ref = first.get("reference")
                            crit = sr.critique_and_revise_reference(
                                chat_fn, inv, ref, c["ws"],
                                include_source=synth_src,
                                include_api_card=True,
                                n_predict=2000) if ref else {
                                    "reference": None, "issues": [],
                                    "status": "no_reference"}
                            refined_ref = crit.get("reference") or ref
                            synth_fields["synthetic_reference"] = refined_ref
                            synth_fields["synthetic_critique"] = {
                                "status": crit.get("status"),
                                "issues": crit.get("issues") or []}
                    source_visible = True if blind else (not SYNTH_PLAIN)
                    if OBLIGATIONS:
                        if blind:
                            import invariant_contract as ic
                            n_ob = len(ic.statement_obligations(inv))
                        else:
                            import invariant_obligations as ob
                            n_ob = len(ob.extract_obligations(inv, workspace))
                        local_tests = min(max(TESTS_PER, n_ob), MAX_TESTS)

                        def _ob_prompt(i, w, k, _src=source_visible,
                                       _t=local_tests, _ref=refined_ref,
                                       _api=(not blind), _synth=blind):
                            if _synth:
                                import invariant_contract as ic2
                                base = ic2.build_statement_obligation_prompt(
                                    i, w, _t, include_source=_src,
                                    include_api_card=_api,
                                    synthetic_source=True)
                            else:
                                import invariant_obligations as ob
                                base = ob.build_obligation_prompt(
                                    i, w, _t, include_source=_src,
                                    include_api_card=_api,
                                    synthetic_source=False)
                            if _ref:
                                import invariant_synthetic_reference as sr2
                                return sr2.append_reference_to_messages(base, _ref)
                            return base
                        prompt_fn = _ob_prompt
                    elif refined_ref:
                        import invariant_synthetic_reference as sr
                        prompt_fn = (lambda i, w, k, _ref=refined_ref,
                                     _src=source_visible, _api=(not blind),
                                     _synth=blind:
                                     sr.build_prompt_with_reference(
                                         i, w, k, _ref, include_source=_src,
                                         include_api_card=_api,
                                         synthetic_source=_synth))
                    if c["id"] in split_ids:
                        import invariant_clause_split as cs
                        rec = cs.generate_clause_records(
                            chat_fn, inv, workspace, n_predict=N_PREDICT,
                            max_n_predict=MAX_N_PREDICT,
                            include_source=source_visible,
                            tests_per_invariant=local_tests,
                            repair_rounds=1, prompt_fn=prompt_fn)
                    else:
                        out = it.generate_validated(
                            chat_fn, [inv], workspace, fanout=1,
                            n_predict=N_PREDICT, max_n_predict=MAX_N_PREDICT,
                            tests_per_invariant=local_tests,
                            include_source=source_visible, repair_rounds=1,
                            prompt_fn=prompt_fn,
                            work_root=c_work,
                            repair_partial=REPAIR_PARTIAL)
                        rec = out[wid]
                    rec.update(synth_fields)
                    if USE_CRITIC and (rec.get("generation") or {}).get("tests"):
                        if CRITIC_VARIANT == "checklist":
                            import invariant_checklist_critic as cc
                            rep_r = cc.critique_and_repair(
                                chat_fn, inv, rec["generation"]["tests"],
                                workspace, rounds=1,
                                include_source=(source_visible and not blind),
                                synthetic_source=blind)
                        else:
                            import invariant_clause_critic as cc
                            rep_r = cc.critique_and_repair(
                                chat_fn, inv, rec["generation"]["tests"], rounds=1)
                        rec["critic"] = rep_r["history"]
                        rec["critic_added"] = (len(rep_r["tests"]) -
                                               len(rec["generation"]["tests"]))
                        rec["generation"]["tests"] = rep_r["tests"]
                    if REPAIR_PARTIAL and (rec.get("generation") or {}).get("tests"):
                        import json as _json
                        new_tests, hist = salvage_suite(
                            chat_fn, inv, rec["generation"]["tests"], workspace,
                            c_work, prompt_fn, n_predict=N_PREDICT,
                            max_n_predict=MAX_N_PREDICT, tests_per=local_tests,
                            synthetic_source=blind)
                        rec["generation"]["tests"] = new_tests
                        rec["salvage"] = hist
                    if SMUT_REPAIR and (rec.get("generation") or {}).get("tests"):
                        import invariant_source_mutants as sm
                        rep_sm = sm.repair_with_source_mutants(
                            chat_fn, inv, rec["generation"]["tests"], workspace,
                            c_work, max_mutants=SMUT_MAX_MUTANTS,
                            rounds=SMUT_REPAIR, n_predict=N_PREDICT)
                        rec["generation"]["tests"] = rep_sm["tests"]
                        rec["smut"] = rep_sm["history"]
                        rec["smut_added"] = rep_sm.get("added", 0)
                    if GAP_REPAIR and (rec.get("generation") or {}).get("tests"):
                        import invariant_obligations as ob
                        rep_gap = ob.repair_gaps(
                            chat_fn, inv, rec["generation"], workspace, c_work,
                            rounds=GAP_REPAIR, n_predict=N_PREDICT,
                            synthetic_source=blind)
                        rec["generation"] = rep_gap["generation"]
                        rec["gap_repair"] = rep_gap["history"]
                        rec["gap_remaining"] = len(rep_gap.get("gaps") or [])
                    rec.setdefault("critic_added", 0)
                    return wid, c["id"], rec

                def gen_one_safe(c, _rep=rep, _use_src=use_src):
                    # Held-out gold data must never enter generation inputs.
                    if "tests" in c or "mutations" in c:
                        raise RuntimeError("gold tests/mutants leaked into generation case")
                    try:
                        wid, cid, rec = gen_one(c, _rep=_rep, _use_src=_use_src)
                        progress({
                            "stage": "case_generated", "case": cid,
                            "rep": _rep,
                            "n_tests": len((rec.get("generation") or {}).get(
                                "tests") or []),
                            "impl_ok": (rec.get("synthetic_impl") or {}).get("ok"),
                            "blind": bool(rec.get("blind_mode"))})
                        return wid, cid, rec
                    except Exception as exc:
                        wid = f"{c['id']}__r{_rep}" if REPEATS > 1 else c["id"]
                        return wid, c["id"], {
                            "generation": None, "repairs": [{"error": str(exc)[:250]}],
                            "critic": None, "critic_added": 0,
                            "error": str(exc)[:250]}

                with ThreadPoolExecutor(max_workers=min(len(public_cases), 8)) as ex:
                    results = list(ex.map(gen_one_safe, public_cases))
                for wid, cid, rec in results:
                    rec["invariant"] = dict(norm_inv[cid])
                    key_gr = f"{stream_name}:{cid}:r{rep}"
                    gens[key_gr] = {
                        "case": next(c for c in public_cases if c["id"] == cid),
                        "inv": norm_inv[cid], "rec": rec}
                    result["raw_generation"][key_gr] = {
                        "cid": cid, "inv": norm_inv[cid], "rec": rec}
                save(result)
                progress({"stage": "generated", "stream": stream_name,
                          "rep": rep, "n": len(results),
                          "critic_added": sum(int(r.get("critic_added") or 0)
                                              for _, _, r in results)})

        # ---- persist raw generation BEFORE stop/yield/CPU grading ----
        result["raw_generation"] = {
            key: {"cid": pack["case"]["id"], "inv": pack["inv"], "rec": pack["rec"]}
            for key, pack in gens.items()}
        save(result)
        progress({"stage": "raw_generation_saved", "n": len(gens)})

        # ---- release GPU before CPU validation ----
        stop_runtime(rt)
        stopped = True
        gpuq_cmd("yield")

        def grade(item):
            return grade_item(item, gold_bank, work_root, SCORE_THRESHOLD)

        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(grade, (key, item)): key
                    for key, item in gens.items()}
            for fut in as_completed(futs):
                key = futs[fut]
                try:
                    key, entry = fut.result()
                except Exception as exc:
                    entry = {"id": key.split(":")[1] if ":" in key else key,
                             "verdict": "grade_error",
                             "error": str(exc)[:300], "mutation_score": None,
                             "gold_mutant_survivors": [], "generated_tests": []}
                result["cases"][key] = entry
                save(result)
                progress({"stage": "part1", "case": key,
                          "verdict": entry.get("verdict"),
                          "score": entry.get("mutation_score"),
                          "coverage": entry.get("coverage"),
                          "n_tests": entry.get("n_tests")})
        # summary
        result["summary"] = _summarize_result(result)
        result["finished_at"] = time.time()
        result["elapsed_s"] = round(time.time() - START, 1)
        save(result)
        progress({"stage": "all_done", **result["summary"]})
    finally:
        if not stopped:
            stop_runtime(rt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
