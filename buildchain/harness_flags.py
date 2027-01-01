from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_twoagent.py")
s = p.read_text(encoding="utf-8")

# start(): configurable KV type + optional MTP for the executor only
s = s.replace('''def start(port: int, ctx: int, model: Path, ple: Path | None, log: Path, ub: int = 256, b: int = 8192):
    cmd = [str(EXEC_EXE), "-m", str(model), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", str(ctx), "-fa", "on", "-ctk", "f16", "-ctv", "f16",
           "-ub", str(ub), "-b", str(b), "-np", "1", "--jinja", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(port)]
    if ple is not None:
        cmd += ["--ple", str(ple)]''',
'''def start(port: int, ctx: int, model: Path, ple: Path | None, log: Path, ub: int = 256, b: int = 8192,
          kv: str = "q8_0", mtp: bool = False):
    cmd = [str(EXEC_EXE), "-m", str(model), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", str(ctx), "-fa", "on", "-ctk", kv, "-ctv", kv,
           "-ub", str(ub), "-b", str(b), "-np", "1", "--jinja", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(port)]
    if ple is not None:
        cmd += ["--ple", str(ple)]
    if mtp:
        # the executor is decode-bound; MTP-3 was +67% decode at 3K in the bench
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]''')

# executor gets MTP + q8 KV (override with QSA_HARNESS_KV / QSA_HARNESS_MTP=0)
s = s.replace('''    exec_p = start(EXEC_PORT, 40960, EXEC_MODEL, EXEC_PLE, log.with_name(log.stem + "-exec.log"))''',
'''    kv = os.environ.get("HARNESS_KV", "q8_0")
    mtp = os.environ.get("HARNESS_MTP", "1") != "0"
    exec_p = start(EXEC_PORT, 40960, EXEC_MODEL, EXEC_PLE, log.with_name(log.stem + "-exec.log"),
                   kv=kv, mtp=mtp)''')
s = s.replace('''        plan_p = start(PLAN_PORT, 12288, PLAN_MODEL, None, log.with_name(log.stem + "-planner.log"),
                       ub=128, b=2048)''',
'''        plan_p = start(PLAN_PORT, 12288, PLAN_MODEL, None, log.with_name(log.stem + "-planner.log"),
                       ub=128, b=2048, kv="q8_0", mtp=False)''')

# smaller caps: 2,500 for act (salvage recovers complete edits if truncated)
s = s.replace("gate=None, n_plan: int = 2400, n_act: int = 6000) -> dict:",
              "gate=None, n_plan: int = 1400, n_act: int = 2500) -> dict:")
s = s.replace("def repair_once(ws: Path, task: dict, log: Path, hint: str, gate=None, n_act: int = 6000) -> dict:",
              "def repair_once(ws: Path, task: dict, log: Path, hint: str, gate=None, n_act: int = 2500) -> dict:")

p.write_text(s, encoding="utf-8")
print("harness server: q8 KV + MTP-3 on the executor, act cap 2500")
