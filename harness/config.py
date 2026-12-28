"""Central typed configuration for the longscope harness.

All environment-variable parsing for the refactored harness lives here.
During the migration, legacy helpers keep their exact previous semantics and
environment variable names while delegating to this module.

Compatibility rule: ``HarnessConfig.from_env()`` reads ``os.environ`` at call
time (no cached singleton) so tests and callers can monkeypatch env vars
between calls.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping

_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")

# Every HARNESS_* flag in scope for phase 2; unknown/new flags are still
# readable through get_env()/HarnessConfig.get() during migration.
ENV_GROUP_SERVER = (
    "HARNESS_EXE", "HARNESS_MODEL", "HARNESS_PLE", "HARNESS_EXEC_PORT",
    "HARNESS_PLAN_PORT", "HARNESS_CTX", "HARNESS_NP", "HARNESS_SPS",
    "HARNESS_KV", "HARNESS_PROFILE", "HARNESS_PATHS",
)
ENV_GROUP_EXECUTION = (
    "HARNESS_REPAIR_ATTEMPTS", "HARNESS_REPAIR_N",
    "HARNESS_REPAIR_PREFETCH", "HARNESS_REPAIR_PREFETCH_FORK",
    "HARNESS_NEXT_PHASE_PREFETCH", "HARNESS_PREFETCH_WAIT_S",
    "HARNESS_PARALLEL_REPAIR", "HARNESS_SELF_REVIEW", "HARNESS_SELF_REVIEW_N",
    "HARNESS_FAIL_FAST_PHASE", "HARNESS_ERROR_ORIGIN_TURN",
    "HARNESS_ERROR_ORIGIN_MAX", "HARNESS_TYPECHECK",
    "HARNESS_REQUIRE_TYPED", "HARNESS_DETERMINISTIC_FIXERS",
    "HARNESS_REPAIR_REASONING", "HARNESS_REPAIR_REASONING_EXTRA",
    "HARNESS_REPAIR_REASONING_BUDGET",
    "HARNESS_REPAIR_REASONING_BUDGET_MESSAGE",
    "HARNESS_REPAIR_DEBUG_PLAN", "HARNESS_REPAIR_DEBUG_N",
    "HARNESS_REPAIR_DEBUG_REASONING_BUDGET",
    "HARNESS_REPAIR_DEBUG_REASONING_MESSAGE",
    "HARNESS_REPAIR_DEBUG_ROUNDS",
    "HARNESS_REPAIR_ESCALATE", "HARNESS_REPAIR_ESCALATE_RAW_ATTEMPTS",
    "HARNESS_REPAIR_ESCALATE_THINKING_ATTEMPTS",
    "HARNESS_SEMANTIC_GATE", "HARNESS_SEMANTIC_GATE_N",
    "HARNESS_SEMANTIC_GATE_REASONING",
    "HARNESS_SEMANTIC_GATE_REASONING_BUDGET",
    "HARNESS_SEMANTIC_GATE_MAX_PROBES",
    "HARNESS_SEMANTIC_GATE_MAX_REPAIRS",
    "HARNESS_DEADLINE_TS", "HARNESS_STOP_AT_JSON",
)
ENV_GROUP_PROMPT = (
    "HARNESS_PACK_CAP", "HARNESS_PROMPT_FINGERPRINTS", "HARNESS_PATH_GRAMMAR",
    "HARNESS_SKELETON", "HARNESS_SKELETON_MAX_CHARS",
    "HARNESS_SKELETON_SOURCE_CAP", "HARNESS_ACT_N", "HARNESS_ACT_CONTINUE",
    "HARNESS_ACT_CONTINUE_ROUNDS", "HARNESS_SURVEY_N",
)
ENV_GROUP_PARALLEL = (
    "HARNESS_IMPL_BRANCHES", "HARNESS_ATTEMPT_PARENT_FORK",
    "HARNESS_MERGE_UNRESOLVED", "HARNESS_STAGE_BARRIER",
    "HARNESS_STAGE_BARRIER_TIMEOUT", "HARNESS_BLOCK_TABLE",
    "HARNESS_LIVE_EVICT_PAGES", "HARNESS_ARCHIVE_PAGES",
)
ENV_GROUP_RUNNER = (
    "HARNESS_PYTEST_XDIST", "HARNESS_ATTEMPT_SYNC",
    "HARNESS_ATTEMPT_SYNC_TIMEOUT", "HARNESS_MODEL_POLICY",
    "HARNESS_FALLBACK_PY312", "HARNESS_ALLOW_DIRECT",
)
KNOWN_ENV_VARS = (
    ENV_GROUP_SERVER + ENV_GROUP_EXECUTION + ENV_GROUP_PROMPT
    + ENV_GROUP_PARALLEL + ENV_GROUP_RUNNER
)


def default_harness_root() -> Path:
    """Repository root for the harness, independent of the drive letter."""
    env = os.environ.get("HARNESS_ROOT", "").strip()
    if env:
        return Path(env).resolve()
    # harness/config.py -> harness package dir -> <whack-arch root>
    return Path(__file__).resolve().parents[1]


def get_env(name: str, default: str | None = None,
            env: Mapping[str, str] | None = None) -> str | None:
    """Raw environment lookup with mapping/default support."""
    src = os.environ if env is None else env
    if name in src:
        return src[name]
    return default


def get_bool(name: str, default: bool = False,
             env: Mapping[str, str] | None = None) -> bool:
    raw = get_env(name, None, env)
    if raw is None:
        return bool(default)
    s = str(raw).strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE or s == "":
        return False
    return bool(default)


def get_int(name: str, default: int, *, minimum: int | None = None,
            env: Mapping[str, str] | None = None) -> int:
    raw = get_env(name, None, env)
    if raw is None or not str(raw).strip():
        return int(default)
    try:
        v = int(str(raw).strip())
    except (TypeError, ValueError):
        return int(default)
    if minimum is not None and v < minimum:
        return int(minimum)
    return v


def get_float(name: str, default: float | None = None,
              env: Mapping[str, str] | None = None) -> float | None:
    raw = get_env(name, None, env)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return default


@dataclass
class ServerConfig:
    exe: str = ""
    model: str = ""
    ple: str = ""
    exec_port: int = 8091
    plan_port: int = 8092
    ctx: int = 131072
    np: int = 8
    profile: str = ""


@dataclass
class ExecutionConfig:
    repair_attempts: int = 4
    repair_n: int = 2500
    repair_prefetch: str = "fork"
    repair_prefetch_fork: bool = True
    next_phase_prefetch: bool = False
    prefetch_wait_s: float = 120.0
    parallel_repair: bool = False
    self_review: bool = False
    self_review_n: int = 700
    fail_fast_phase: bool = False
    error_origin_turn: bool = False
    error_origin_max: int = 2
    typecheck: str = "fast"
    require_typed: bool = False
    deterministic_fixers: bool = False
    repair_reasoning: bool = False
    repair_reasoning_extra: int = 1600
    repair_reasoning_budget: int | None = None
    repair_reasoning_budget_message: str = ""
    repair_debug_plan: bool = False
    repair_debug_n: int = 2500
    repair_debug_reasoning_budget: int = 4096
    repair_debug_reasoning_message: str = ""
    repair_debug_rounds: int = 4
    repair_escalate: bool = False
    repair_escalate_raw_attempts: int = 1
    repair_escalate_thinking_attempts: int = 1
    semantic_gate: bool = False
    semantic_gate_n: int = 2000
    semantic_gate_reasoning: bool = True
    semantic_gate_reasoning_budget: int = 1600
    semantic_gate_max_probes: int = 8
    semantic_gate_max_repairs: int = 2
    deadline_ts: float | None = None


@dataclass
class PromptConfig:
    pack_cap: int = 160000
    prompt_fingerprints: bool = True
    path_grammar: str = "always"
    skeleton: bool = False


@dataclass
class PathsConfig:
    root: Path = field(default_factory=default_harness_root)
    tasks_dir: Path | None = None
    runs_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.tasks_dir is None:
            self.tasks_dir = self.root / "buildchain" / "longscope"
        if self.runs_dir is None:
            self.runs_dir = self.root / "agent" / "runs"


@dataclass
class HarnessConfig:
    """Typed view over all harness environment flags for one invocation."""
    server: ServerConfig = field(default_factory=ServerConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    raw_env: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "HarnessConfig":
        src = dict(os.environ if env is None else env)

        def s(name: str, default: str = "") -> str:
            v = src.get(name)
            return default if v is None else str(v)

        prefetch_raw = s("HARNESS_REPAIR_PREFETCH", "").strip().lower()
        if prefetch_raw in ("0", "off", "false", "no", "none"):
            prefetch_mode = "off"
        elif prefetch_raw in ("", "1", "true", "yes", "fork"):
            if (prefetch_raw == "" and
                    s("HARNESS_NEXT_PHASE_PREFETCH", "0").strip().lower()
                    in _TRUE):
                prefetch_mode = "next_phase"
            else:
                prefetch_mode = "fork"
        elif prefetch_raw in ("full", "prefix", "legacy"):
            prefetch_mode = "fork"
        elif prefetch_raw in ("next", "next_phase", "next-phase"):
            prefetch_mode = "next_phase"
        else:
            prefetch_mode = "fork"

        tc = s("HARNESS_TYPECHECK", "fast").strip().lower()
        typecheck = tc if tc in ("fast", "mypy", "off") else "fast"

        deadline = get_float("HARNESS_DEADLINE_TS", None, src)
        if deadline is not None and deadline <= 0:
            deadline = None

        budget_raw = s("HARNESS_REPAIR_REASONING_BUDGET", "").strip()
        repair_reasoning_budget = None
        if budget_raw:
            try:
                repair_reasoning_budget = max(0, int(budget_raw))
            except (TypeError, ValueError):
                repair_reasoning_budget = None

        root = Path(src.get("HARNESS_ROOT") or default_harness_root())
        tasks = Path(src["HARNESS_TASKS_DIR"]) if src.get("HARNESS_TASKS_DIR") \
            else root / "buildchain" / "longscope"
        runs = Path(src["HARNESS_RUNS_DIR"]) if src.get("HARNESS_RUNS_DIR") \
            else root / "agent" / "runs"

        return cls(
            server=ServerConfig(
                exe=s("HARNESS_EXE", ""),
                model=s("HARNESS_MODEL", ""),
                ple=s("HARNESS_PLE", ""),
                exec_port=get_int("HARNESS_EXEC_PORT", 8091, env=src),
                plan_port=get_int("HARNESS_PLAN_PORT", 8092, env=src),
                ctx=get_int("HARNESS_CTX", 131072, minimum=1024, env=src),
                np=get_int("HARNESS_NP", 8, minimum=1, env=src),
                profile=s("HARNESS_PROFILE", ""),
            ),
            execution=ExecutionConfig(
                repair_attempts=get_int(
                    "HARNESS_REPAIR_ATTEMPTS", 4, minimum=1, env=src),
                repair_n=get_int("HARNESS_REPAIR_N", 2500, minimum=1, env=src),
                repair_prefetch=prefetch_mode,
                repair_prefetch_fork=get_bool(
                    "HARNESS_REPAIR_PREFETCH_FORK", True, src),
                next_phase_prefetch=get_bool(
                    "HARNESS_NEXT_PHASE_PREFETCH", False, src),
                prefetch_wait_s=float(get_float(
                    "HARNESS_PREFETCH_WAIT_S", 120.0, src) or 120.0),
                parallel_repair=get_bool("HARNESS_PARALLEL_REPAIR", False, src),
                self_review=get_bool("HARNESS_SELF_REVIEW", False, src),
                self_review_n=get_int(
                    "HARNESS_SELF_REVIEW_N", 700, minimum=1, env=src),
                fail_fast_phase=get_bool(
                    "HARNESS_FAIL_FAST_PHASE", False, src),
                error_origin_turn=get_bool(
                    "HARNESS_ERROR_ORIGIN_TURN", False, src),
                error_origin_max=get_int(
                    "HARNESS_ERROR_ORIGIN_MAX", 2, minimum=0, env=src),
                typecheck=typecheck,
                require_typed=get_bool("HARNESS_REQUIRE_TYPED", False, src),
                deterministic_fixers=get_bool(
                    "HARNESS_DETERMINISTIC_FIXERS", False, src),
                repair_reasoning=get_bool(
                    "HARNESS_REPAIR_REASONING", False, src),
                repair_reasoning_extra=get_int(
                    "HARNESS_REPAIR_REASONING_EXTRA", 1600,
                    minimum=0, env=src),
                repair_reasoning_budget=repair_reasoning_budget,
                repair_reasoning_budget_message=s(
                    "HARNESS_REPAIR_REASONING_BUDGET_MESSAGE", ""),
                repair_debug_plan=get_bool(
                    "HARNESS_REPAIR_DEBUG_PLAN", False, src),
                repair_debug_n=get_int(
                    "HARNESS_REPAIR_DEBUG_N", 2500, minimum=1, env=src),
                repair_debug_reasoning_budget=get_int(
                    "HARNESS_REPAIR_DEBUG_REASONING_BUDGET", 4096,
                    minimum=0, env=src),
                repair_debug_reasoning_message=s(
                    "HARNESS_REPAIR_DEBUG_REASONING_MESSAGE", ""),
                repair_debug_rounds=get_int(
                    "HARNESS_REPAIR_DEBUG_ROUNDS", 4, minimum=0, env=src),
                repair_escalate=get_bool(
                    "HARNESS_REPAIR_ESCALATE", False, src),
                repair_escalate_raw_attempts=get_int(
                    "HARNESS_REPAIR_ESCALATE_RAW_ATTEMPTS", 1,
                    minimum=0, env=src),
                repair_escalate_thinking_attempts=get_int(
                    "HARNESS_REPAIR_ESCALATE_THINKING_ATTEMPTS", 1,
                    minimum=0, env=src),
                semantic_gate=get_bool(
                    "HARNESS_SEMANTIC_GATE", False, src),
                semantic_gate_n=get_int(
                    "HARNESS_SEMANTIC_GATE_N", 2000, minimum=1, env=src),
                semantic_gate_reasoning=get_bool(
                    "HARNESS_SEMANTIC_GATE_REASONING", True, src),
                semantic_gate_reasoning_budget=get_int(
                    "HARNESS_SEMANTIC_GATE_REASONING_BUDGET", 1600,
                    minimum=0, env=src),
                semantic_gate_max_probes=get_int(
                    "HARNESS_SEMANTIC_GATE_MAX_PROBES", 8,
                    minimum=1, env=src),
                semantic_gate_max_repairs=get_int(
                    "HARNESS_SEMANTIC_GATE_MAX_REPAIRS", 2,
                    minimum=1, env=src),
                deadline_ts=deadline,
            ),
            prompt=PromptConfig(
                pack_cap=get_int("HARNESS_PACK_CAP", 160000, minimum=1, env=src),
                prompt_fingerprints=get_bool(
                    "HARNESS_PROMPT_FINGERPRINTS", True, src),
                path_grammar=s("HARNESS_PATH_GRAMMAR", "always"),
                skeleton=get_bool("HARNESS_SKELETON", False, src),
            ),
            paths=PathsConfig(root=root, tasks_dir=tasks, runs_dir=runs),
            raw_env={k: v for k, v in src.items() if k.startswith("HARNESS_")},
        )

    def get(self, name: str, default: str | None = None) -> str | None:
        """Compatibility raw lookup for not-yet-typed flags."""
        return self.raw_env.get(name, default)

    def bool(self, name: str, default: bool = False) -> bool:
        return get_bool(name, default, self.raw_env)

    def int(self, name: str, default: int, *, minimum: int | None = None) -> int:
        return get_int(name, default, minimum=minimum, env=self.raw_env)

    def to_public_dict(self) -> dict:
        """Serializable summary for diagnostics / provenance (no secrets)."""
        d = asdict(self)
        d["paths"] = {
            "root": str(self.paths.root),
            "tasks_dir": str(self.paths.tasks_dir),
            "runs_dir": str(self.paths.runs_dir),
        }
        d["raw_env"] = dict(self.raw_env)
        return d
