"""Generic per-task model/context policy (no task-id hard-coding).

Enabled with HARNESS_MODEL_POLICY=auto.  Estimates the harness prompt/context
footprint from the actual task + workspace using the same prompt builders the
executor uses, adds a conservative reserve for repair/agent-test turns, and
selects a small low-VRAM profile at 65536 when it fits comfortably; otherwise
the larger 131072 profile.  Explicit HARNESS_MODEL/HARNESS_PLE/HARNESS_CTX
values override the corresponding auto choice.

The policy is about context fit, not task names: any codebase/task goes
through the same estimator.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_ROOT = ROOT / "models" / "qwen4-35b-a3b-iq2xxs"

DEFAULT_CHARS_PER_TOKEN = 3.0
DEFAULT_RESERVE_BASE = 8000
DEFAULT_RESERVE_PER_PHASE = 2000
DEFAULT_SMALL_CTX = 65536
DEFAULT_LARGE_CTX = 131072
DEFAULT_SMALL_MAX_FRACTION = 0.65  # ~42.6K of 65K; leaves headroom for LRU/cached slots
MIN_CHARS_PER_TOKEN = 1.0
MAX_CHARS_PER_TOKEN = 1000.0
MAX_POLICY_CTX = 1_048_576
MAX_RESERVE_TOKENS = 20_000_000


def _finite_float(value: object, default: float) -> float:
    """Parse a finite float, falling back to default for bad/empty/non-finite input."""
    if value is None:
        return default
    if isinstance(value, str) and not value.strip():
        return default
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(out):
        return default
    return out


def _bounded_float(value: object, default: float, lo: float, hi: float) -> float:
    out = _finite_float(value, default)
    return max(lo, min(hi, out))


def _bounded_int(value: object, default: int, lo: int, hi: int) -> int:
    if isinstance(value, str) and not value.strip():
        return max(lo, min(hi, default))
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return max(lo, min(hi, default))
    if not math.isfinite(num):
        return max(lo, min(hi, default))
    try:
        out = int(num)
    except (ValueError, OverflowError):
        return max(lo, min(hi, default))
    return max(lo, min(hi, out))


def default_profiles() -> dict[str, dict]:
    return {
        "small": {
            "model": str(MODEL_ROOT / "UD-IQ2_S" / "Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf"),
            "ple": str(MODEL_ROOT / "UD-IQ2_S" / "Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf"),
            "ctx": DEFAULT_SMALL_CTX,
        },
        "large": {
            "model": str(MODEL_ROOT / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"),
            "ple": str(MODEL_ROOT / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"),
            "ctx": DEFAULT_LARGE_CTX,
        },
    }


def _task_phases(task: dict) -> list[dict]:
    raw = task.get("phases") if isinstance(task, dict) else []
    phases = [p for p in raw if isinstance(p, dict)] if isinstance(raw, list) else []
    try:
        phases.sort(key=lambda p: int(p.get("id", 0)))
    except Exception:
        try:
            phases.sort(key=lambda p: str(p.get("id", "")))
        except Exception:
            pass
    if not phases:
        phases = [{"id": 1, "goal": "implement the task"}]
    return phases


def estimate_task_peak(ws: Path, task: dict, *, planned=None,
                       chars_per_token: float | None = None,
                       reserve_base: int | None = None,
                       reserve_per_phase: int | None = None) -> dict:
    """Estimate the peak harness prompt/slot footprint for a task/workspace.

    Uses EXECUTOR_SYS + build_common_context + phase contract/live files for
    each task phase, then adds a reserve for repair/agent-test/tool turns and
    generated tokens.  Falls back to a rough spec/file-size estimate if the
    prompt builders cannot run.
    """
    env = os.environ
    raw_cpt = chars_per_token if chars_per_token is not None else env.get(
        "HARNESS_POLICY_CHARS_PER_TOKEN")
    cpt = _bounded_float(raw_cpt, DEFAULT_CHARS_PER_TOKEN,
                         MIN_CHARS_PER_TOKEN, MAX_CHARS_PER_TOKEN)
    raw_rb = reserve_base if reserve_base is not None else env.get(
        "HARNESS_POLICY_RESERVE_BASE")
    raw_rpp = reserve_per_phase if reserve_per_phase is not None else env.get(
        "HARNESS_POLICY_RESERVE_PER_PHASE")
    rb = _bounded_int(raw_rb, DEFAULT_RESERVE_BASE, 0, MAX_RESERVE_TOKENS)
    rpp = _bounded_int(raw_rpp, DEFAULT_RESERVE_PER_PHASE, 0, MAX_RESERVE_TOKENS)
    phases = _task_phases(task)
    raw_spec = task.get("spec") if isinstance(task, dict) else []
    spec = "\n".join(str(x) for x in raw_spec) if isinstance(raw_spec, list) else str(raw_spec or "")
    planned_arg = planned if planned is not None else {"phases": phases}
    initial_tokens: list[int] = []
    method = "prompt_builder"
    try:
        import longscope_twoagent as ta  # local import: no server startup
        ta_planned = planned_arg
        for ph in phases:
            common = ta.build_common_context(ws, task, spec, ta_planned,
                                             phase=ph, phases=phases)
            base = common + f"PHASE {ph.get('id')}: {ph.get('goal')}\n"
            contract = ta.phase_contract_text(ws, task, ph)
            live = ta.live_files_for_phase(ws, ph, task)
            dirs = (f"- Implement the phase goal in the target files: "
                    f"{ph.get('goal')}. Preserve existing public signatures and "
                    f"keep visible tests passing.")
            act_msg = (base + f"\nDIRECTIVES:\n{dirs}\n\n{contract}"
                       + (("\n\n" + live) if live else "") + "\n\nJSON:")
            prompt = (ta.EXECUTOR_SYS.strip() + "\n\n" + act_msg.strip() + "\n\n{").strip()
            initial_tokens.append(int(math.ceil(len(prompt) / cpt)))
    except Exception:
        method = "fallback"
        chars = len(spec) + 6000 * len(phases)
        raw_files = task.get("required_files") if isinstance(task, dict) else []
        raw_extra = task.get("extra_context") if isinstance(task, dict) else []
        files = list(raw_files if isinstance(raw_files, list) else []) + list(
            raw_extra if isinstance(raw_extra, list) else [])
        for rel in files:
            try:
                p = Path(ws) / str(rel)
                if p.is_file():
                    chars += min(p.stat().st_size, 160000)
            except OSError:
                pass
        # Visible tests and manifest are part of the executor prompt too.
        try:
            vis = list((ROOT / "buildchain" / "longscope" / str(task.get("id") or "")
                        / "visible").glob("*.py"))
            for p in vis:
                chars += min(p.stat().st_size, 24000)
        except OSError:
            pass
        initial_tokens = [int(math.ceil(chars / cpt))]

    max_initial = max(initial_tokens) if initial_tokens else 0
    reserve = max(0, rb) + max(0, rpp) * max(1, len(phases))
    return {
        "method": method,
        "phases": len(phases),
        "initial_prompt_tokens": max_initial,
        "reserve_tokens": reserve,
        "estimated_peak_tokens": max_initial + reserve,
        "chars_per_token": cpt,
    }


def resolve_policy(ws: Path, task: dict, *, env=None, profiles: dict | None = None,
                   estimate: dict | None = None) -> dict:
    """Choose model/PLE/ctx for a task from its estimated context footprint."""
    env = os.environ if env is None else env
    profs = profiles or default_profiles()
    small = dict(profs["small"])
    large = dict(profs["large"])
    small_ctx = _bounded_int(
        env.get("HARNESS_POLICY_SMALL_CTX"), int(small.get("ctx") or DEFAULT_SMALL_CTX),
        512, MAX_POLICY_CTX)
    large_ctx = _bounded_int(
        env.get("HARNESS_POLICY_LARGE_CTX"), int(large.get("ctx") or DEFAULT_LARGE_CTX),
        512, MAX_POLICY_CTX)
    small["ctx"] = small_ctx
    large["ctx"] = large_ctx
    max_frac = _bounded_float(env.get("HARNESS_POLICY_SMALL_MAX_FRACTION"),
                              DEFAULT_SMALL_MAX_FRACTION, 0.0, 1.0)
    default_threshold = int(small_ctx * max_frac)
    raw_max_tokens = env.get("HARNESS_POLICY_SMALL_MAX_TOKENS")
    max_tokens = _bounded_int(raw_max_tokens, 0, 0, MAX_POLICY_CTX)
    threshold = max_tokens if max_tokens > 0 else default_threshold
    est = estimate if estimate is not None else estimate_task_peak(ws, task)
    if not isinstance(est, dict):
        est = {}
    peak = _bounded_int(est.get("estimated_peak_tokens"), 0, 0, 1 << 62)

    explicit_model = str(env.get("HARNESS_MODEL") or "").strip()
    explicit_ple = str(env.get("HARNESS_PLE") or "").strip()
    explicit_ctx = str(env.get("HARNESS_CTX") or "").strip()

    if explicit_model:
        name = Path(explicit_model).name.lower()
        if "iq2_s" in name:
            chosen, profile = small, "small"
        elif "iq2_xxs" in name:
            chosen, profile = large, "large"
        else:
            chosen = dict(small if peak <= threshold else large)
            profile = "explicit"
        model = explicit_model
        ple = explicit_ple or chosen["ple"]
        ctx = (_bounded_int(explicit_ctx, int(chosen["ctx"]), 1, MAX_POLICY_CTX)
               if explicit_ctx else int(chosen["ctx"]))
        reason = "explicit HARNESS_MODEL"
    else:
        small_ok = Path(small["model"]).is_file() and Path(small["ple"]).is_file()
        large_ok = Path(large["model"]).is_file() and Path(large["ple"]).is_file()
        if peak <= threshold and small_ok:
            chosen, profile = small, "small"
            reason = f"estimated_peak {peak} <= small threshold {threshold}"
        elif large_ok:
            chosen, profile = large, "large"
            reason = (f"estimated_peak {peak} > small threshold {threshold}"
                      if peak > threshold else "small profile files missing")
        else:
            chosen, profile = small, "small"
            reason = "large profile missing; smallest available profile"
        model = explicit_model or chosen["model"]
        ple = explicit_ple or chosen["ple"]
        ctx = (_bounded_int(explicit_ctx, int(chosen["ctx"]), 1, MAX_POLICY_CTX)
               if explicit_ctx else int(chosen["ctx"]))
    return {
        "profile": profile,
        "model": model,
        "ple": ple,
        "ctx": ctx,
        "reason": reason,
        "estimated_peak_tokens": peak,
        "initial_prompt_tokens": est.get("initial_prompt_tokens"),
        "reserve_tokens": est.get("reserve_tokens"),
        "small_threshold": threshold,
        "estimate": est,
    }


def apply_policy(ws: Path, task: dict, *, env=None, profiles: dict | None = None,
                 estimate: dict | None = None) -> dict:
    """Resolve and write HARNESS_MODEL/HARNESS_PLE/HARNESS_CTX into the env."""
    env = os.environ if env is None else env
    info = resolve_policy(ws, task, env=env, profiles=profiles, estimate=estimate)
    env["HARNESS_MODEL"] = info["model"]
    env["HARNESS_PLE"] = info["ple"]
    env["HARNESS_CTX"] = str(info["ctx"])
    return info


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Estimate task context and choose model profile")
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--task", required=True, type=Path,
                    help="task.json path or buildchain/longscope/<id> directory")
    ap.add_argument("--apply", action="store_true", help="print env exports")
    args = ap.parse_args()
    tp = args.task
    if tp.is_dir():
        tp = tp / "task.json"
    task = json.loads(tp.read_text(encoding="utf-8"))
    info = resolve_policy(args.repo, task)
    print(json.dumps(info, indent=2, sort_keys=True))
    if args.apply:
        print(f"set HARNESS_MODEL={info['model']}")
        print(f"set HARNESS_PLE={info['ple']}")
        print(f"set HARNESS_CTX={info['ctx']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
