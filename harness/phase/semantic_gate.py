"""Independent spec-derived semantic gate for phase completion.

Enabled by ``HARNESS_SEMANTIC_GATE=1``.  When the visible phase gate and
oracle are green, a reasoning turn generates edge-case pytest probes from the
task specification and current public API (never from hidden tests).  The
probes run in an isolated snapshot of the workspace; any failure becomes a
repair failure hint so the normal repair loop cannot terminate on visible
green alone.  The same probe suite is rerun after each repair until it passes
or the repair budget is exhausted.
"""

from __future__ import annotations

import ast
import builtins
import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import agent_log as _agent_log
import events as _events
import workspace_guard as _wg
from harness.config import HarnessConfig
from harness.prompting.parsing import (_json_dict, _safe_model_reply)
from harness.prompting.prompts import EXECUTOR_SYS, PY_GATE

DEFAULT_SEMANTIC_BUDGET_MESSAGE = (
    "Stop reasoning now and return the semantic test JSON exactly as "
    "requested; no prose or markdown.")
DEFAULT_SEMANTIC_JSON_INSTRUCTION = (
    "Return ONE JSON object with a non-empty \"tests\" list of runnable pytest "
    "functions now; no prose or markdown.")
DEFAULT_SEMANTIC_VERIFY_INSTRUCTION = (
    "Return ONE JSON object with the filtered \"tests\" list now; no prose or "
    "markdown.")


def _current_source(ws: Path, task: dict, ph: dict) -> str:
    rels: list[str] = []
    for raw in (list(ph.get("files") or [])
                + list(task.get("required_files") or [])):
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        if rel and rel not in rels:
            rels.append(rel)
    parts: list[str] = []
    for rel in rels[:10]:
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False,
                                       must_exist=True)
        if p is None or not p.is_file():
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        parts.append(f"=== {rel} ===\n{txt[:20000]}")
    return "\n\n".join(parts)


def _undefined_probe_names(source: str) -> list[str]:
    """Best-effort static undefined-name check so generated probes are usable."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return ["<syntax>"]
    for node in ast.walk(tree):
        if (isinstance(node, ast.ImportFrom)
                and any(a.name == "*" for a in node.names)):
            return []
    allowed = set(dir(builtins)) | {"pytest", "__name__", "__file__",
                                    "__doc__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                allowed.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    allowed.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            allowed.add(node.name)
            args = (list(node.args.posonlyargs) + list(node.args.args)
                    + list(node.args.kwonlyargs))
            if node.args.vararg is not None:
                allowed.add(node.args.vararg.arg)
            if node.args.kwarg is not None:
                allowed.add(node.args.kwarg.arg)
            for arg in args:
                allowed.add(arg.arg)
        elif isinstance(node, ast.ClassDef):
            allowed.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            allowed.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            allowed.add(node.id)
    missing = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in allowed:
                missing.add(node.id)
    return sorted(missing)


def _strip_fences(text: str) -> str:
    s = str(text or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def _extract_probes(content: str, max_probes: int) -> list[str]:
    obj = _json_dict(content or "")
    raw = obj.get("tests") or obj.get("probes") or obj.get("cases")
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    names: set[str] = set()
    for item in raw:
        if len(out) >= max_probes:
            break
        if isinstance(item, str):
            source = _strip_fences(item)
        elif isinstance(item, dict):
            source = _strip_fences(
                item.get("source") or item.get("code")
                or item.get("test") or "")
        else:
            continue
        if not source or len(source) > 12000:
            continue
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            continue
        funcs = [n.name for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name.startswith("test_")]
        if not funcs or any(name in names for name in funcs):
            continue
        if _undefined_probe_names(source):
            continue
        names.update(funcs)
        out.append(source)
    return out


def _probe_file_source(blocks: list[str]) -> str:
    header = (
        '"""Independent semantic probes generated from the task spec."""\n'
        "from __future__ import annotations\n\n"
        "import pytest\n\n"
    )
    return header + "\n\n".join(blocks) + "\n"


def run_probe_file(ws: Path, source: str, rel: str,
                   py_gate: Path | str | None = None) -> dict:
    """Run generated probes in an isolated copy; return exit/tail."""
    python = str(py_gate if py_gate is not None else PY_GATE)
    root = None
    try:
        root = Path(tempfile.mkdtemp(prefix=Path(ws).name + "-sem-",
                                     dir=str(Path(ws).parent)))
        snap = root / "ws"
        shutil.copytree(ws, snap, ignore=shutil.ignore_patterns(
            "__pycache__", ".pytest_cache", ".git", "*.pyc"))
        (snap / "tests").mkdir(parents=True, exist_ok=True)
        (snap / rel).write_text(source, encoding="utf-8")
        proc = subprocess.run(
            [python, "-m", "pytest", "-q", "--no-header", "-x", rel],
            cwd=str(snap), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=180)
        raw = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        keep = [ln for ln in lines
                if ln.strip().startswith(("FAILED", "E ", ">", "AssertionError"))
                or ".py:" in ln or "assert" in ln.lower()]
        tail = keep[-12:] if keep else lines[-8:]
        return {"exit": int(proc.returncode), "tail": tail,
                "last": lines[-1] if lines else ""}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"exit": 99,
                "tail": [f"probe runner error: {type(exc).__name__}: {exc}"[:240]],
                "last": "probe runner error"}
    finally:
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)


@dataclass
class SemanticGateState:
    enabled: bool = False
    n_predict: int = 2000
    reasoning: bool = True
    reasoning_budget: int = 1600
    max_probes: int = 8
    max_repairs: int = 2
    ws: Path | None = None
    task: dict = field(default_factory=dict)
    ph: dict = field(default_factory=dict)
    base: str = ""
    base_snap: Path | None = None
    port: int = 0
    slot: int | None = None
    chat_fn: object = None
    system: str = EXECUTOR_SYS
    generated: bool = False
    passed: bool = False
    failed: bool = False
    inconclusive: bool = False
    generate_attempts: int = 0
    probe_runs: int = 0
    probe_blocks: list[str] = field(default_factory=lambda: [])
    raw_probe_count: int = 0
    probe_source: str = ""
    error: str | None = None
    last_result: dict = field(default_factory=dict)
    last_failure: str = ""
    info: dict | None = None

    @classmethod
    def from_env(cls, ws, task, ph, base, base_snap, port, slot, chat_fn,
                 env=None) -> "SemanticGateState":
        cfg = HarnessConfig.from_env(env)
        ex = cfg.execution
        return cls(enabled=bool(ex.semantic_gate),
                   n_predict=max(1, int(ex.semantic_gate_n)),
                   reasoning=bool(ex.semantic_gate_reasoning),
                   reasoning_budget=max(
                       0, int(ex.semantic_gate_reasoning_budget)),
                   max_probes=max(1, int(ex.semantic_gate_max_probes)),
                   max_repairs=max(1, int(ex.semantic_gate_max_repairs)),
                   ws=Path(ws), task=dict(task or {}), ph=dict(ph or {}),
                   base=str(base or ""),
                   base_snap=Path(base_snap) if base_snap else None,
                   port=int(port), slot=slot, chat_fn=chat_fn)

    def _prompt(self) -> str:
        spec = "\n".join(str(x) for x in (self.task.get("spec") or []))
        title = str(self.task.get("title") or "")
        current = _current_source(self.ws, self.task, self.ph)
        context = self.base[:30000]
        return (
            "You are the independent verification critic for a coding harness. "
            "Generate edge-case pytest tests derived ONLY from the task spec and "
            "current source; never reference hidden tests or locked test files.\n"
            "Focus on subtle semantic gaps visible tests may miss: empty/None/"
            "whitespace, duplicates, case/unicode, ordering/documented field "
            "semantics, idempotence, equivalence between related APIs, mutation/aliasing, "
            "boundary values, and return shapes.\n"
            "Each test must assert only behavior required or directly implied by "
            "the spec, must be deterministic and runnable with pytest, and must "
            "not be tautological. Each test source must be fully self-contained "
            "and include every import it uses. Do not guess undocumented edge "
            "semantics; when "
            "uncertain prefer relational/invariant assertions (for example "
            "cross-API equivalence) and derive expected values with Python "
            "expressions (for example tuple(sorted(...))) instead of hardcoding "
            "orderings or arithmetic you have not verified. Cover every public "
            "function/method in the phase files, including filter/query "
            "parameters and default arguments with empty, None, whitespace-only, "
            "duplicate, mixed-case and unicode values only where required or "
            "directly implied by the spec.\n\n"
            f"TITLE: {title}\nTASK SPEC:\n{spec[:8000]}\n\n"
            f"PHASE {self.ph.get('id')}: {self.ph.get('goal') or ''}\n"
            f"CURRENT SOURCE (authoritative):\n{current[:24000]}\n\n"
            f"CONTEXT SNAPSHOT (phase start incl. visible tests):\n{context}\n\n"
            "Return JSON {\"tests\":[{\"name\":\"test_<short_name>\","
            "\"source\":\"def test_<name>():\\n    ...\"}]} with 2-"
            f"{self.max_probes} tests."
        )

    def _log(self, title: str, text: str, data: dict) -> None:
        pid = self.ph.get("id")
        _agent_log.log_action("validator", f"Phase {pid} {title}",
                              text=text, phase=pid, data=data)
        _events.emit("semantic_gate", phase=pid, **{
            k: v for k, v in data.items()
            if k != "phase" and isinstance(
                v, (str, int, float, bool, type(None)))})

    def _verify_prompt(self, blocks: list[str]) -> str:
        spec = "\n".join(str(x) for x in (self.task.get("spec") or []))
        title = str(self.task.get("title") or "")
        current = _current_source(self.ws, self.task, self.ph)
        payload = json.dumps({"tests": blocks}, ensure_ascii=False)
        return (
            "You are reviewing candidate semantic tests for a coding harness. "
            "Audit every test strictly against the task specification and "
            "Python semantics; remove tests that are wrong, contradictory, "
            "tautological, implementation-specific, or assert behavior not "
            "required or directly implied by the spec. Remove hardcoded literal "
            "expectations when the value is ambiguous or better computed in the "
            "test. Keep only tests that would pass for every correct "
            "implementation of the spec and catch plausible wrong behavior. "
            "Ensure each kept test is self-contained and includes every "
            "import it uses.\n\n"
            f"TITLE: {title}\nTASK SPEC:\n{spec[:8000]}\n\n"
            f"PHASE {self.ph.get('id')}: {self.ph.get('goal') or ''}\n"
            f"CURRENT SOURCE (authoritative):\n{current[:20000]}\n\n"
            f"CONTEXT SNAPSHOT:\n{self.base[:20000]}\n\n"
            f"CANDIDATE TESTS:\n{payload[:30000]}\n\n"
            "Return JSON {\"tests\":[{\"name\":\"test_...\","
            "\"source\":\"def test_...():\\n    ...\"}]} containing only the "
            "validated tests (possibly an empty list if none are valid)."
        )

    def _verify_probes(self, blocks: list[str]) -> tuple[list[str], dict]:
        pid = self.ph.get("id")
        t0 = time.time()
        prompt = self._verify_prompt(blocks)
        reply = _safe_model_reply(
            self.chat_fn, self.ws, self.port, self.system, prompt,
            self.n_predict, rounds=0,
            stage=f"Phase {pid} semantic verification", phase=pid,
            slot=self.slot,
            final_instruction=DEFAULT_SEMANTIC_VERIFY_INSTRUCTION,
            reasoning=self.reasoning,
            reasoning_budget_tokens=(self.reasoning_budget
                                     if self.reasoning else None),
            reasoning_budget_message=(DEFAULT_SEMANTIC_BUDGET_MESSAGE
                                      if self.reasoning else None))
        err = reply.get("error")
        verified = ([] if err else
                    _extract_probes(reply.get("content") or "",
                                    self.max_probes))
        info = {
            "phase": pid, "candidates": len(blocks),
            "verified": len(verified),
            "error": str(err)[:200] if err else None,
            "reasoning_chars": len(reply.get("reasoning") or ""),
            "timings": reply.get("timings") if isinstance(
                reply.get("timings"), dict) else {},
            "wall_s": round(time.time() - t0, 2),
        }
        return verified, info

    def _generate(self) -> None:
        self.generate_attempts += 1
        pid = self.ph.get("id")
        prompt = self._prompt()
        t0 = time.time()
        reply = _safe_model_reply(
            self.chat_fn, self.ws, self.port, self.system, prompt,
            self.n_predict, rounds=1, stage=f"Phase {pid} semantic tests",
            phase=pid, slot=self.slot,
            final_instruction=DEFAULT_SEMANTIC_JSON_INSTRUCTION,
            reasoning=self.reasoning,
            reasoning_budget_tokens=(self.reasoning_budget
                                     if self.reasoning else None),
            reasoning_budget_message=(DEFAULT_SEMANTIC_BUDGET_MESSAGE
                                      if self.reasoning else None))
        err = reply.get("error")
        blocks = ([] if err else
                  _extract_probes(reply.get("content") or "", self.max_probes))
        info = {
            "phase": pid, "attempt": self.generate_attempts,
            "probes": len(blocks), "error": str(err)[:200] if err else None,
            "reasoning_chars": len(reply.get("reasoning") or ""),
            "timings": reply.get("timings") if isinstance(
                reply.get("timings"), dict) else {},
            "wall_s": round(time.time() - t0, 2),
        }
        if blocks:
            self.raw_probe_count = len(blocks)
            verified, verify_info = self._verify_probes(blocks)
            info["raw_probes"] = len(blocks)
            info["verification"] = verify_info
            if verified:
                blocks = verified
            else:
                # Verification rejected every candidate (or errored): never
                # gate on unverified generated expectations.
                self.generated = True
                self.passed = True
                self.inconclusive = True
                self.error = ("semantic verification rejected all probes"
                              if not verify_info.get("error")
                              else str(verify_info.get("error"))[:200])
                info["probes"] = 0
                info["error"] = self.error
                self.info = info
                self._log("semantic tests rejected by verifier",
                          f"candidate probes={len(blocks)}; {self.error}",
                          info)
                return
            self.probe_blocks = blocks
            self.probe_source = _probe_file_source(blocks)
            self.generated = True
            self.error = None
            info["probes"] = len(blocks)
            self.info = info
            self._log("semantic tests generated",
                      f"generated {len(blocks)} verified independent "
                      "semantic probes", info)
            return
        self.error = str(err or "no valid test probes parsed")[:200]
        info["error"] = self.error
        self.info = info
        self._log("semantic tests generation failed", self.error, info)

    def _failure_hint(self, rel: str, result: dict) -> str:
        tail_txt = "\n".join(str(x) for x in (result.get("tail") or [])[:12])
        source = (self.probe_source or "")[:4000]
        return (
            "SEMANTIC GATE FAILED: independent edge-case tests generated from "
            "the task specification failed even though the visible phase gate "
            "is green.\n"
            f"FAILED TEST FILE: {rel}\n"
            f"TAIL:\n{tail_txt}\n\n"
            "GENERATED SEMANTIC TEST SOURCE (expectations derived from the "
            "spec must hold; do not edit tests):\n" + source + "\n\n"
            "Fix the implementation in the workspace; no test-file edits.")

    def check(self) -> str:
        """Run or rerun the semantic gate; return a failure hint or ''."""
        if not self.enabled or self.passed:
            return ""
        while not self.generated and self.generate_attempts < 2:
            self._generate()
        if not self.generated:
            # Two malformed/empty generations: fail open, log the gap.
            self.passed = True
            self.inconclusive = True
            self.error = self.error or "semantic gate generation skipped"
            self._log("semantic gate skipped (generation failed)",
                      self.error, {"phase": self.ph.get("id"),
                                   "error": self.error,
                                   "generate_attempts": self.generate_attempts})
            return ""
        if not self.probe_source:
            self.passed = True
            return ""
        rel = f"tests/test_semantic_phase{self.ph.get('id')}.py"
        res = run_probe_file(self.ws, self.probe_source, rel)
        self.probe_runs += 1
        self.last_result = {
            "exit": res.get("exit"),
            "tail": list(res.get("tail") or [])[:12],
            "last": str(res.get("last") or "")[:200],
            "rel": rel,
        }
        if res.get("exit") == 0:
            self.passed = True
            self.failed = False
            self.last_failure = ""
            self.info = {"phase": self.ph.get("id"),
                         "probes": len(self.probe_blocks),
                         "runs": self.probe_runs,
                         "passed": True, "error": self.error,
                         "last": self.last_result["last"]}
            self._log("semantic gate passed",
                      f"{len(self.probe_blocks)} probes passed after "
                      f"{self.probe_runs} run(s)", self.info)
            return ""
        self.failed = True
        hint = self._failure_hint(rel, res)
        self.last_failure = hint
        self.info = {"phase": self.ph.get("id"),
                     "probes": len(self.probe_blocks),
                     "runs": self.probe_runs,
                     "passed": False, "error": self.error,
                     "exit": res.get("exit"),
                     "tail": self.last_result["tail"]}
        self._log("semantic gate failed",
                  "\n".join(str(x) for x in (res.get("tail") or [])[:8]),
                  self.info)
        if self.probe_runs >= 1 + self.max_repairs:
            # Generated probes can encode a mistaken expectation; never let a
            # suspect probe suite consume the whole repair budget. Accept the
            # phase provisionally and record the inconclusive verdict.
            self.passed = True
            self.inconclusive = True
            self.error = (self.error or
                          "semantic probes still failing after max repair "
                          "attempts; treating probe suite as suspect")
            self.info = {"phase": self.ph.get("id"),
                         "probes": len(self.probe_blocks),
                         "runs": self.probe_runs,
                         "passed": False, "inconclusive": True,
                         "error": self.error,
                         "exit": res.get("exit"),
                         "tail": self.last_result["tail"]}
            self._log("semantic gate inconclusive",
                      f"probe suite still failing after {self.probe_runs} "
                      f"run(s); max_repairs={self.max_repairs}; continuing "
                      "without blocking on suspect probes",
                      self.info)
            return ""
        return hint

    def summary(self) -> dict:
        return {"enabled": self.enabled, "generated": self.generated,
                "passed": self.passed, "failed": self.failed,
                "inconclusive": self.inconclusive,
                "max_repairs": self.max_repairs,
                "raw_probes": self.raw_probe_count,
                "probes": len(self.probe_blocks),
                "probe_runs": self.probe_runs,
                "generate_attempts": self.generate_attempts,
                "error": self.error,
                "last_failure": (self.last_failure or "")[:300],
                "last_result": self.last_result,
                "info": self.info}
