"""Headless GUI configuration/preview/diff helpers (moved from gui_config.py)."""
from __future__ import annotations

import sys

from harness.compat import CallProxy

LEGACY_MODULE = 'gui_config'


def _sync_gui_config_globals() -> None:
    """Refresh module globals from the legacy module (monkeypatch compat)."""
    legacy = sys.modules.get(LEGACY_MODULE)
    if legacy is None:
        return
    g = globals()
    for k, v in vars(legacy).items():
        if k.startswith("__") or k == '_sync_gui_config_globals':
            continue
        g[k] = v



def available_tasks() -> list[str]:
    _sync_gui_config_globals()
    return _hp.available_tasks(TASKS)


def default_task_id() -> str:
    _sync_gui_config_globals()
    tid = _hp.default_task_id(TASKS)
    if tid:
        return tid
    tasks = available_tasks()
    return tasks[0] if tasks else ""


def task_package(task_dir: Path | None = None) -> str:
    _sync_gui_config_globals()
    td = Path(task_dir) if task_dir is not None else None
    if td is None:
        tid = default_task_id()
        td = TASKS / tid if tid else None
    pkg = _hp.task_package(td) if td is not None else ""
    return pkg or _hp.default_package(TASKS)


def default_package() -> str:
    _sync_gui_config_globals()
    return task_package(None)


def default_config() -> dict[str, Any]:
    """Fresh default values for every control."""
    _sync_gui_config_globals()
    cfg: dict[str, Any] = {}
    for f in FIELDS:
        v = f["default"]
        if isinstance(v, list):
            v = list(v)
        cfg[f["key"]] = v
    return cfg


def _coerce_bool(value: Any) -> bool:
    _sync_gui_config_globals()
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _coerce_finite_float(value: Any, default: float) -> float | None:
    _sync_gui_config_globals()
    if isinstance(value, str) and not value.strip():
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _clamp_field(field: dict[str, Any], value: float | int) -> float | int:
    _sync_gui_config_globals()
    if "min" in field and value < field["min"]:
        value = field["min"]
    if "max" in field and value > field["max"]:
        value = field["max"]
    return value


def coerce_config(data: dict[str, Any] | None) -> dict[str, Any]:
    """Fill missing keys from defaults and coerce types."""
    _sync_gui_config_globals()
    cfg = default_config()
    for k, v in (data if isinstance(data, dict) else {}).items():
        if k not in FIELDS_BY_KEY:
            continue
        field = FIELDS_BY_KEY[k]
        kind = field["kind"]
        if kind == "bool":
            v = _coerce_bool(v)
        elif kind == "int":
            f = _coerce_finite_float(v, 0.0)
            if f is None:
                v = field["default"]
            else:
                try:
                    v = int(f)
                except (ValueError, OverflowError):
                    v = field["default"]
                else:
                    v = _clamp_field(field, v)
        elif kind == "float":
            f = _coerce_finite_float(v, 0.0)
            if f is None:
                v = field["default"]
            else:
                v = _clamp_field(field, f)
        elif kind in ("str", "text"):
            v = "" if v is None else str(v)
        cfg[k] = v
    return cfg


def _resolve(cfg: dict[str, Any], value: str | Path) -> Path:
    _sync_gui_config_globals()
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (ROOT / p)


def planned_changes_path(cfg: dict[str, Any]) -> Path:
    _sync_gui_config_globals()
    return _resolve(cfg, cfg.get("planned_changes_file") or "results/planned_changes.md")


def save_planned_changes(cfg: dict[str, Any]) -> Path:
    _sync_gui_config_globals()
    p = planned_changes_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(str(cfg.get("planned_changes") or ""), encoding="utf-8")
    return p


def live_answers_path(cfg: dict[str, Any]) -> Path:
    _sync_gui_config_globals()
    out = _resolve(cfg, cfg.get("output") or "results/gui_run.json")
    return out.with_suffix(".live_answers.json")


def agent_log_path(cfg: dict[str, Any]) -> Path:
    _sync_gui_config_globals()
    out = _resolve(cfg, cfg.get("output") or "results/gui_run.json")
    return out.with_suffix(".agent_log.jsonl")


def agent_log_md_path(cfg: dict[str, Any]) -> Path:
    _sync_gui_config_globals()
    out = _resolve(cfg, cfg.get("output") or "results/gui_run.json")
    return out.with_suffix(".agent_log.md")


def env_for(cfg: dict[str, Any]) -> dict[str, str]:
    """Environment variables for every exposed flag (defaults included)."""
    _sync_gui_config_globals()
    env: dict[str, str] = {}
    policy_auto = str(cfg.get("HARNESS_MODEL_POLICY") or "").strip().lower() in (
        "auto", "1", "on", "true", "yes")
    auto_overridable = {"HARNESS_MODEL", "HARNESS_PLE", "HARNESS_CTX"}
    for key in ENV_KEYS:
        val = cfg.get(key, FIELDS_BY_KEY[key]["default"])
        if key in OPTIONAL_EMPTY_ENVS and str(val).strip() == "":
            continue
        if policy_auto and key in auto_overridable:
            # GUI widgets always carry default values.  Under the auto policy
            # omit untouched defaults so model_policy can choose the profile;
            # non-default user values remain explicit overrides.
            default = FIELDS_BY_KEY[key]["default"]
            if str(val).strip() == str(default).strip():
                continue
        if key in BOOL_ENVS:
            env[key] = "1" if bool(val) else "0"
        else:
            env[key] = str(val)
    if cfg.get("live_wait", True):
        env["HARNESS_ALIGN_WAIT_SEC"] = str(int(cfg.get("live_wait_timeout") or 0))
        env["HARNESS_ALIGN_WAIT_FILE"] = str(live_answers_path(cfg))
    return env


def split_extra_context(value: str | list[str] | None) -> list[str]:
    _sync_gui_config_globals()
    items = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
    out: list[str] = []
    for item in items:
        for part in str(item).replace("\n", ",").split(","):
            f = part.strip().replace("\\", "/")
            if f and f not in out:
                out.append(f)
    return out


def args_for(cfg: dict[str, Any]) -> list[str]:
    """Full command (without gpuq wrapper) for longscope_task.py."""
    _sync_gui_config_globals()
    args = [
        str(cfg.get("python_exe") or PYTHON_EXE),
        str(TOOLS / "longscope_task.py"),
        "--task", str(cfg.get("task") or default_task_id()),
        "--mode", str(cfg.get("mode", "agent")),
        "--planner", str(cfg.get("planner", "model")),
        "--protocol", str(cfg.get("protocol", "design")),
        "--out", str(_resolve(cfg, cfg.get("output") or "results/gui_run.json")),
    ]
    mp = int(cfg.get("max_phases") or 0)
    if mp > 0:
        args += ["--max-phases", str(mp)]
    attempts = int(cfg.get("attempts") or 1)
    if attempts > 1:
        args += ["--attempts", str(attempts)]
        parallel = int(cfg.get("parallel") or 0)
        if parallel > 0:
            args += ["--parallel", str(parallel)]
    if not cfg.get("oracle", True):
        args += ["--no-oracle"]
    if cfg.get("oracle_strict"):
        args += ["--oracle-strict"]
    answers = str(cfg.get("answers") or "").strip()
    if answers:
        args += ["--answers", str(_resolve(cfg, answers))]
    plan_file = str(cfg.get("plan_file") or "").strip()
    if plan_file:
        args += ["--plan-file", str(_resolve(cfg, plan_file))]
    if str(cfg.get("planned_changes") or "").strip():
        args += ["--planned-changes", str(planned_changes_path(cfg))]
    for f in split_extra_context(cfg.get("extra_context")):
        args += ["--extra-context", f]
    return args


def launch_command(cfg: dict[str, Any]) -> list[str]:
    """Command line to launch a run, wrapped in gpuq when requested."""
    _sync_gui_config_globals()
    cmd = args_for(cfg)
    if cfg.get("use_gpuq", True):
        gpuq = [str(cfg.get("gpuq_cmd") or GPUQ), "submit",
                "--name", str(cfg.get("job_name") or "gui-harness"),
                "--timeout", str(int(cfg.get("timeout_s") or 5400))]
        vram = int(cfg.get("vram_mb") or 0)
        if vram > 0:
            gpuq += ["--vram", str(vram)]
        for k, v in env_for(cfg).items():
            gpuq += ["--env", f"{k}={v}"]
        return gpuq + ["--"] + cmd
    return cmd


def _cmd_quote_arg(arg: str) -> str:
    """Quote one argument for cmd.exe using MS C runtime rules.

    Besides spaces/quotes, cmd metacharacters force quoting so the command
    line remains safe when pasted into a script.  Control characters are
    rendered as visible escapes so the preview stays one line per command.
    """
    _sync_gui_config_globals()
    arg = str(arg)
    if any(ch in arg for ch in "\n\r\t\x00"):
        out_chars: list[str] = []
        for ch in arg:
            if ch == "\n":
                out_chars.append("\\n")
            elif ch == "\r":
                out_chars.append("\\r")
            elif ch == "\t":
                out_chars.append("\\t")
            elif ch == "\x00":
                out_chars.append("\\0")
            else:
                out_chars.append(ch)
        arg = "".join(out_chars)
    if arg and not _CMD_NEEDS_QUOTE.search(arg):
        return arg
    out = ['"']
    backslashes = 0
    for ch in arg:
        if ch == "\\":
            backslashes += 1
        elif ch == '"':
            out.append("\\" * (backslashes * 2 + 1))
            out.append('"')
            backslashes = 0
        else:
            if backslashes:
                out.append("\\" * backslashes)
                backslashes = 0
            out.append(ch)
    if backslashes:
        out.append("\\" * (backslashes * 2))
    out.append('"')
    return "".join(out)


def _cmd_command_line(argv: list[str]) -> str:
    _sync_gui_config_globals()
    return " ".join(_cmd_quote_arg(x) for x in argv)


def _cmd_env_value(value: str) -> str:
    """Escape an env value for a single cmd ``set`` line.

    Simple values stay unquoted (``set KEY=value``) so the preview remains
    readable.  Values with cmd metacharacters are caret-escaped, ``%`` is
    doubled for batch files, and control characters are rendered as visible
    escapes on the same line instead of breaking the script into extra lines.
    """
    _sync_gui_config_globals()
    value = str(value)
    if _CMD_SIMPLE_ENV.fullmatch(value):
        return value
    out: list[str] = []
    for ch in value:
        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\x00":
            out.append("\\0")
        elif ch == "%":
            out.append("%%")
        elif ch in '^&|<>()"':
            out.append("^" + ch)
        else:
            out.append(ch)
    return "".join(out)


def preview_command(cfg: dict[str, Any]) -> str:
    """Copy-pasteable Windows script representation of env + launch command."""
    _sync_gui_config_globals()
    lines = [f"cd /d {subprocess.list2cmdline([str(ROOT)])}"]
    env_items = list(env_for(cfg).items())
    cmd_line = _cmd_command_line(launch_command(cfg)).replace("%", "%%")
    needs_disable_delayed = (
        "!" in cmd_line
        or any("!" in str(k) or "!" in str(v) for k, v in env_items))
    if needs_disable_delayed:
        lines.append("setlocal DisableDelayedExpansion")
    for k, v in env_items:
        lines.append(f"set {k}={_cmd_env_value(v)}")
    lines.append(cmd_line)
    return "\n".join(lines)


def estimate_tokens(text: str) -> int:
    """Cheap token estimate used for the context budget display (~4 chars/tok)."""
    _sync_gui_config_globals()
    return (len(text) + 3) // 4 if text else 0


def list_repo_files(repo: Path | None = None,
                    package: str | None = None) -> list[str]:
    _sync_gui_config_globals()
    repo = Path(repo or REPO)
    if not repo.exists():
        return []
    pkg = str(package if package is not None else default_package()).strip()
    pattern = f"{pkg}/**/*.py" if pkg else "**/*.py"
    return sorted(p.relative_to(repo).as_posix() for p in repo.glob(pattern))


def _read_capped(path: Path, cap_chars: int = 24000) -> tuple[str, bool]:
    _sync_gui_config_globals()
    try:
        s = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "", False
    if len(s) > cap_chars:
        return s[:cap_chars] + "\n# ... truncated ...\n", True
    return s, False


def _mapped_visible_sources(task_dir: Path) -> list[tuple[str, Path]]:
    _sync_gui_config_globals()
    vis = task_dir / "visible"
    try:
        if not vis.is_dir():
            return []
        srcs = [p for p in vis.rglob("*.py") if p.is_file()]
    except OSError:
        return []
    out: list[tuple[str, Path]] = []
    for p in sorted(srcs, key=lambda x: x.relative_to(vis).as_posix()):
        try:
            rel_name = p.relative_to(vis).as_posix().replace("/", "_")
        except ValueError:
            continue
        out.append((f"tests/test_ls_visible_{rel_name}", p))
    return out


def _resolve_repo_rel(repo: Path, rel: object) -> tuple[str, Path] | None:
    """Resolve a repository-relative path safely inside ``repo``.

    Rejects absolute/drive paths, ``..`` traversal, NUL bytes and symlink
    escapes.  Returns ``(canonical_rel, resolved_path)`` or ``None``.
    """
    _sync_gui_config_globals()
    raw = str(rel or "").strip()
    if not raw or "\x00" in raw:
        return None
    norm = raw.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        return None
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    try:
        base = Path(repo).resolve()
        target = Path(repo).joinpath(*parts).resolve()
    except (OSError, RuntimeError):
        return None
    try:
        target.relative_to(base)
    except ValueError:
        return None
    return "/".join(parts), target


def _preview_highlight_blocks(text: str, view: str, included: list[dict],
                             visible_map: dict[str, Path]) -> list[dict]:
    """Exact 0-based line ranges for syntax highlighting inside a preview."""
    _sync_gui_config_globals()
    lines = text.splitlines()
    blocks: list[dict] = []
    if view == "design":
        vis_keys = set(visible_map)
        markers: list[tuple[int, str]] = []
        for i, line in enumerate(lines):
            m = re.fullmatch(r"# (\S+)", line)
            if m and m.group(1) in vis_keys:
                markers.append((i, m.group(1)))
        for idx, (i, rel) in enumerate(markers):
            end = markers[idx + 1][0] if idx + 1 < len(markers) else len(lines)
            for j in range(i + 1, end):
                if lines[j].strip() == "REQUIRED FILES:":
                    end = j
                    break
            blocks.append({"path": rel, "header": i, "start": i + 1, "end": end})
        return blocks
    by_path = {f["path"]: f for f in included}
    for i, line in enumerate(lines):
        m = re.fullmatch(r"===== FILE: (.+?) =====", line)
        if m and m.group(1) in by_path:
            f = by_path[m.group(1)]
            blocks.append({"path": m.group(1), "header": i, "start": i + 1,
                           "end": min(len(lines), i + 1 + int(f.get("lines") or 0))})
    for i, line in enumerate(lines):
        if line.startswith("API INDEX"):
            end = len(lines)
            for j in range(i + 1, len(lines)):
                if lines[j].strip() == "TASK:":
                    end = j
                    break
            blocks.append({"lang": "api", "start": i + 1, "end": end})
            break
    return blocks


def build_input_preview(cfg: dict[str, Any], view: str | None = None,
                        repo: Path | None = None, task_dir: Path | None = None) -> dict[str, Any]:
    """Assemble the full model input for the selected task/protocol.

    ``view``: "executor" (cached phase prompt), "design" (D1 requirements
    turn), or "files" (raw inputs).  Nothing is silently truncated in the
    displayed view: files that hit the per-file 24k cap or the total pack cap
    are listed in ``warnings`` / ``truncated_files``.
    """
    _sync_gui_config_globals()
    repo = Path(repo or REPO)
    task_id = str(cfg.get("task") or default_task_id())
    task_dir = Path(task_dir or (TASKS / task_id))
    task_warning = ""
    try:
        task = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        if not isinstance(task, dict):
            raise ValueError("task.json must contain a JSON object")
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        task = {}
        task_warning = (f"Missing or invalid task.json: {task_dir / 'task.json'} "
                        f"({type(exc).__name__})")
    raw_spec = task.get("spec")
    spec_lines = [str(x) for x in raw_spec] if isinstance(raw_spec, list) else []
    spec = "\n".join(spec_lines)
    raw_required = task.get("required_files")
    required_all = ([str(x) for x in raw_required if isinstance(x, str) and x.strip()]
                    if isinstance(raw_required, list) else [])
    required: list[str] = []
    extra = split_extra_context(cfg.get("extra_context"))
    visible_map = dict(_mapped_visible_sources(task_dir))
    vis_paths = list(visible_map)
    extra = [f for f in extra if f not in required_all and f not in visible_map]

    files: list[tuple[str, Path, str]] = []
    rejected: list[str] = []
    for rel in required_all:
        resolved = _resolve_repo_rel(repo, rel)
        if resolved is None:
            rejected.append(rel)
            continue
        required.append(rel)
        files.append((resolved[0], resolved[1], "required"))
    for rel in extra:
        resolved = _resolve_repo_rel(repo, rel)
        if resolved is None:
            rejected.append(rel)
            continue
        files.append((resolved[0], resolved[1], "extra"))
    for rel in vis_paths:
        files.append((rel, visible_map[rel], "visible"))

    raw_cap = cfg.get("HARNESS_PACK_CAP")
    pack_cap = _safe_int(raw_cap) if str(raw_cap if raw_cap is not None else "").strip() else 160000
    if pack_cap <= 0:
        pack_cap = 160000
    packed_chunks: list[str] = []
    included: list[dict[str, Any]] = []
    missing: list[str] = []
    unreadable: list[str] = []
    truncated_files: list[str] = []
    total = 0
    omitted_for_cap = False
    for rel, src, kind in files:
        if not src.exists():
            missing.append(rel)
            continue
        if not src.is_file():
            unreadable.append(rel)
            continue
        text, was_truncated = _read_capped(src)
        chunk = f"\n\n===== FILE: {rel} =====\n{text}"
        if total + len(chunk) > pack_cap:
            omitted_for_cap = True
            break
        packed_chunks.append(chunk)
        total += len(chunk)
        included.append({"path": rel, "chars": len(text), "kind": kind,
                         "lines": len(text.splitlines()), "truncated": was_truncated})
        if was_truncated:
            truncated_files.append(rel)
    packed = "".join(packed_chunks)

    import sys
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    import longscope_twoagent as ta
    import design as de
    manifest = ta.module_manifest(repo)
    existing = [f["path"] for f in included if (repo / f["path"]).exists()]
    api_idx = ta.api_index(repo, existing) if existing else ""

    if view is None:
        view = "design" if str(cfg.get("protocol")) == "design" else "executor"

    plan_block = planned_changes_block(cfg.get("planned_changes") or "")
    if view == "design":
        # D1 requirements turn, including any resolved clarifications
        clar_block = ""
        answers_path = str(cfg.get("answers") or "").strip()
        if answers_path:
            clar = de.load_clarifications(_resolve(cfg, answers_path))
            clar_block = de._clar_block(clar)
        vis_src_parts = []
        for rel in vis_paths:
            src = visible_map[rel]
            try:
                if not src.is_file():
                    continue
                s = src.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            vis_src_parts.append(f"# {rel}\n{s}")
        vis_text = "\n\n".join(vis_src_parts)[:6000]
        required_txt = ", ".join(required)
        user = (clar_block + plan_block
                + "SPEC:\n" + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(spec_lines))
                + f"\n\nVISIBLE TESTS:\n{vis_text}"
                + f"\n\nREQUIRED FILES:\n{required_txt}")
        text = de.REQ_SYS.strip() + "\n\n" + user
    elif view == "files":
        parts = ["# TASK SPEC\n" + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(spec_lines))]
        if plan_block:
            parts.append("# USER PLANNED CHANGES\n" + str(cfg.get("planned_changes") or "").strip())
        if packed:
            parts.append(packed.strip())
        text = "\n\n".join(parts) + "\n"
    else:
        raw_phases = task.get("phases") if isinstance(task.get("phases"), list) else []
        phases = [p for p in raw_phases if isinstance(p, dict)]
        if not phases:
            phases = [{"id": 1, "goal": "first phase"}]
        try:
            phases.sort(key=lambda p: p.get("id", 0))
        except TypeError:
            phases.sort(key=lambda p: str(p.get("id", "")))
        first = phases[0]
        user = ("You are working in a Python repository. The context below is the current source.\n"
                f"{manifest}{packed}\n{api_idx}\nTASK:\n{spec}\n\n{plan_block}"
                f"PHASE {first.get('id', 1)}: {first.get('goal', '')}\n")
        text = ta.EXECUTOR_SYS.strip() + "\n\n" + user

    ctx = _safe_int(cfg.get("HARNESS_CTX"))
    if ctx <= 0:
        ctx = 131072
    tokens = estimate_tokens(text)
    warnings = []
    if task_warning:
        warnings.append(task_warning)
    if rejected:
        warnings.append("Rejected unsafe paths: " + ", ".join(rejected))
    if missing:
        warnings.append("Missing files: " + ", ".join(missing))
    if unreadable:
        warnings.append("Unreadable or non-file paths: " + ", ".join(unreadable))
    if truncated_files:
        warnings.append("Per-file 24k cap hit: " + ", ".join(truncated_files))
    if omitted_for_cap:
        warnings.append(f"Remaining files omitted at pack cap {pack_cap} chars")
    highlight_blocks = _preview_highlight_blocks(text, view, included, visible_map)
    usage = (100.0 * tokens / ctx) if ctx > 0 else 0.0
    if usage > 100:
        warnings.append(f"Estimated input ({tokens} tokens) exceeds context window ({ctx})")
    return {
        "view": view,
        "text": text,
        "highlight_blocks": highlight_blocks,
        "chars": len(text),
        "tokens_est": tokens,
        "ctx_tokens": ctx,
        "usage_pct": min(100.0, max(0.0, usage)),
        "raw_usage_pct": usage,
        "files": included,
        "missing": missing,
        "rejected": rejected,
        "unreadable": unreadable,
        "truncated_files": truncated_files,
        "omitted_for_cap": omitted_for_cap,
        "warnings": warnings,
        "spec_lines": len(spec_lines),
        "required_files": required,
    }


def _baseline_bytes(rel: str, baseline_repo: Path, task_dir: Path) -> bytes | None:
    _sync_gui_config_globals()
    if rel.startswith("tests/test_ls_visible_"):
        for mapped_rel, src in _mapped_visible_sources(task_dir):
            if mapped_rel == rel:
                try:
                    return src.read_bytes()
                except OSError:
                    return None
        orig = rel[len("tests/test_ls_visible_"):]
        # Fall back to the direct name for synthetic fixtures that do not
        # list the file under the task's visible directory.
        if orig and "/" not in orig and "\\" not in orig and ".." not in orig:
            p = task_dir / "visible" / orig
            try:
                return p.read_bytes() if p.exists() else None
            except OSError:
                return None
        return None
    p = baseline_repo / rel
    if p.exists():
        try:
            return p.read_bytes()
        except OSError:
            return None
    return None  # agent-written test or new file has no baseline


def _current_bytes(ws: Path, rel: str) -> bytes | None:
    _sync_gui_config_globals()
    p = ws / rel
    return p.read_bytes() if p.exists() else None


def _line_counts(base: str | None, cur: str | None) -> tuple[int, int]:
    _sync_gui_config_globals()
    a = (base or "").splitlines()
    b = (cur or "").splitlines()
    added = removed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if tag in ("replace", "insert"):
            added += j2 - j1
        if tag in ("replace", "delete"):
            removed += i2 - i1
    return added, removed


def discover_changed_files(ws: Path | None, task_dir: Path,
                           baseline_repo: Path | None = None) -> list[dict[str, Any]]:
    """Files the executor changed relative to the pristine repo / visible tests."""
    _sync_gui_config_globals()
    if ws is None:
        return []
    ws = Path(ws)
    if not ws.exists():
        return []
    baseline_repo = Path(baseline_repo or REPO)
    pkg = task_package(task_dir) or default_package()
    pattern = f"{pkg}/**/*.py" if pkg else "**/*.py"
    rels: set[str] = set()
    for p in ws.glob(pattern):
        rels.add(p.relative_to(ws).as_posix())
    for p in (ws / "tests").glob("test_agent_*.py") if (ws / "tests").exists() else []:
        rels.add(p.relative_to(ws).as_posix())
    for p in (ws / "tests").glob("test_ls_visible_*.py") if (ws / "tests").exists() else []:
        rels.add(p.relative_to(ws).as_posix())
    for p in baseline_repo.glob(pattern):
        rels.add(p.relative_to(baseline_repo).as_posix())
    for rel, src in _mapped_visible_sources(task_dir):
        if (ws / rel).exists() or src.exists():
            rels.add(rel)
    out: list[dict[str, Any]] = []
    for rel in sorted(rels):
        if rel.startswith("tests/test_ls_hidden_"):
            continue
        b = _baseline_bytes(rel, baseline_repo, task_dir)
        c = _current_bytes(ws, rel)
        if b == c:
            continue
        if b is None:
            status = "A"
        elif c is None:
            status = "D"
        else:
            status = "M"
        added, removed = _line_counts(
            b.decode("utf-8", "replace") if b is not None else None,
            c.decode("utf-8", "replace") if c is not None else None)
        mtime = 0.0
        p = ws / rel
        if p.exists():
            try:
                mtime = p.stat().st_mtime
            except OSError:
                pass
        out.append({"path": rel, "status": status, "added": added,
                    "removed": removed, "mtime": mtime})
    return out


def compute_diff(ws: Path | None, task_dir: Path, rel: str,
                 baseline_repo: Path | None = None) -> dict[str, Any]:
    """Unified diff for one changed file."""
    _sync_gui_config_globals()
    baseline_repo = Path(baseline_repo or REPO)
    b = _baseline_bytes(rel, baseline_repo, Path(task_dir)) if ws else None
    c = _current_bytes(Path(ws), rel) if ws else None
    base_text = b.decode("utf-8", "replace") if b is not None else None
    cur_text = c.decode("utf-8", "replace") if c is not None else None
    lines = list(difflib.unified_diff(
        (base_text or "").splitlines(), (cur_text or "").splitlines(),
        fromfile=f"baseline/{rel}" if base_text is not None else "/dev/null",
        tofile=f"current/{rel}" if cur_text is not None else "/dev/null",
        lineterm="", n=3))
    added, removed = _line_counts(base_text, cur_text)
    return {"baseline": base_text, "current": cur_text, "diff": "\n".join(lines),
            "added": added, "removed": removed}


def _as_dict(value: Any) -> dict[str, Any]:
    _sync_gui_config_globals()
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    _sync_gui_config_globals()
    return value if isinstance(value, list) else []


def _safe_int(value: Any) -> int:
    _sync_gui_config_globals()
    if isinstance(value, str) and not value.strip():
        return 0
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not math.isfinite(f):
        return 0
    try:
        return int(f)
    except (ValueError, OverflowError):
        return 0


def _safe_len(value: Any) -> int:
    _sync_gui_config_globals()
    return len(value) if isinstance(value, (list, tuple, dict)) else 0


def summarize_run_result(out_path: str | Path) -> dict[str, Any] | None:
    _sync_gui_config_globals()
    p = Path(out_path)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(d, dict):
        return None
    ta = _as_dict(d.get("two_agent"))
    des = _as_dict(ta.get("design"))
    design_doc = _as_dict(des.get("design"))
    gates = _as_dict(d.get("gates"))
    visible_gate = _as_dict(gates.get("visible"))
    hidden_gate = _as_dict(gates.get("hidden"))
    calls = _as_list(ta.get("calls"))
    phases = []
    for ph in _as_list(ta.get("phases")):
        if not isinstance(ph, dict):
            continue
        gate = _as_dict(ph.get("gate"))
        orc = _as_dict(ph.get("oracle"))
        phases.append({
            "phase": ph.get("phase"),
            "gate_exit": gate.get("exit"),
            "oracle_ok": orc.get("ok"),
            "applied": _safe_len(ph.get("applied")),
            "rejected": _safe_len(ph.get("rejected")),
        })
    oracle = _as_dict(d.get("oracle"))
    corpus = _as_dict(d.get("corpus"))
    integ = _as_dict(d.get("integrity"))
    atests = _as_list(ta.get("agent_tests"))
    muts = [m for m in _as_list(ta.get("mutation")) if isinstance(m, dict)]
    mutation = {"total": sum(_safe_int(m.get("total")) for m in muts),
                "killed": sum(_safe_int(m.get("killed")) for m in muts),
                "survived": sum(_safe_len(m.get("survived")) for m in muts),
                "uncovered": sum(_safe_len(m.get("uncovered")) for m in muts)}
    repairs = [c for c in calls
               if isinstance(c, dict) and "-repair" in str(c.get("stage", ""))]
    out_name = d.get("outcome")
    outcome_detail = _as_dict(d.get("outcome_detail"))
    reasons = _as_list(outcome_detail.get("reasons"))
    if not out_name:
        try:
            if str(TOOLS) not in sys.path:
                sys.path.insert(0, str(TOOLS))
            import outcome as _outcome
            oc = _outcome.compute_outcome(d)
            if isinstance(oc, dict):
                out_name = oc.get("outcome")
                reasons = reasons or _as_list(oc.get("reasons"))
        except Exception:
            pass
    ok_val = d.get("ok")
    if out_name:
        try:
            if str(TOOLS) not in sys.path:
                sys.path.insert(0, str(TOOLS))
            import outcome as _outcome
            ok_val = _outcome.outcome_allows_ok(
                str(out_name), str(d.get("mode") or "agent"),
                red_expected=bool(d.get("red_expected") or d.get("mode") == "red"))
        except Exception:
            pass
    oracle_final = _as_dict(oracle.get("final"))
    oracle_gate = _as_dict(d.get("oracle_gate"))
    questions = _as_list(d.get("clarification_questions")) or _as_list(des.get("questions"))
    return {
        "path": str(p),
        "task": d.get("task"),
        "mode": d.get("mode"),
        "protocol": ta.get("protocol") or d.get("protocol"),
        "ok": ok_val,
        "outcome": out_name,
        "schema_version": d.get("schema_version"),
        "harness_version": d.get("harness_version"),
        "reasons": reasons,
        "elapsed_s": d.get("elapsed_s"),
        "workspace": d.get("workspace"),
        "visible_exit": visible_gate.get("exit"),
        "hidden_exit": hidden_gate.get("exit"),
        "oracle_ok": oracle_final.get("ok") if oracle else d.get("oracle_ok"),
        "oracle_counts": oracle_gate.get("counts"),
        "corpus_ok": corpus.get("ok") if corpus else d.get("corpus_ok"),
        "corpus_regressions": _as_list(corpus.get("regressions")),
        "integrity_ok": integ.get("ok"),
        "integrity_tamper": (_as_list(integ.get("tamper_attempts"))
                             or _as_list(d.get("integrity_tamper"))),
        "design_status": des.get("status") or d.get("design_status"),
        "design_rounds": des.get("rounds"),
        "design_elapsed_s": des.get("elapsed_s"),
        "design_requirements": _safe_len(design_doc.get("requirements")),
        "design_tests": _safe_len(design_doc.get("tests")),
        "design_phases": _safe_len(design_doc.get("phases")),
        "questions": questions,
        "clarifications": _as_list(des.get("clarifications")),
        "questions_file": d.get("questions_file"),
        "phases": phases,
        "repair_calls": len(repairs),
        "repair_applied": sum(_safe_len(c.get("applied")) for c in repairs),
        "repair_rejected": sum(_safe_len(c.get("rejected")) for c in repairs),
        "agent_tests_kept": sum(1 for a in atests if isinstance(a, dict)
                                and a.get("written") and not a.get("discarded")
                                and not a.get("vacuous")),
        "agent_tests": len(atests),
        "mutation": mutation,
        "verification": _as_dict(d.get("verification")),
    }


def answers_template(questions: list[dict[str, Any]]) -> dict[str, Any]:
    _sync_gui_config_globals()
    return {"clarifications": [
        {"id": q.get("id"), "question": q.get("text") or q.get("question", ""),
         "why": q.get("why", ""), "options": q.get("options") or [],
         "default": q.get("default"), "answer": ""}
        for q in questions]}


def save_answers(path: str | Path, answers: dict[str, str],
                 questions: list[dict[str, Any]]) -> Path:
    _sync_gui_config_globals()
    tpl = answers_template(questions)
    for entry in tpl["clarifications"]:
        key = entry["id"] if entry["id"] is not None else ""
        entry["answer"] = str(answers.get(key, "") or "")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(tpl, indent=1), encoding="utf-8")
    return p

# --- late-bound compatibility proxies ---
_available_tasks_impl = available_tasks
available_tasks = CallProxy('available_tasks', _available_tasks_impl, legacy_name=LEGACY_MODULE)
_default_task_id_impl = default_task_id
default_task_id = CallProxy('default_task_id', _default_task_id_impl, legacy_name=LEGACY_MODULE)
_task_package_impl = task_package
task_package = CallProxy('task_package', _task_package_impl, legacy_name=LEGACY_MODULE)
_default_package_impl = default_package
default_package = CallProxy('default_package', _default_package_impl, legacy_name=LEGACY_MODULE)
_default_config_impl = default_config
default_config = CallProxy('default_config', _default_config_impl, legacy_name=LEGACY_MODULE)
__coerce_bool_impl = _coerce_bool
_coerce_bool = CallProxy('_coerce_bool', __coerce_bool_impl, legacy_name=LEGACY_MODULE)
__coerce_finite_float_impl = _coerce_finite_float
_coerce_finite_float = CallProxy('_coerce_finite_float', __coerce_finite_float_impl, legacy_name=LEGACY_MODULE)
__clamp_field_impl = _clamp_field
_clamp_field = CallProxy('_clamp_field', __clamp_field_impl, legacy_name=LEGACY_MODULE)
_coerce_config_impl = coerce_config
coerce_config = CallProxy('coerce_config', _coerce_config_impl, legacy_name=LEGACY_MODULE)
__resolve_impl = _resolve
_resolve = CallProxy('_resolve', __resolve_impl, legacy_name=LEGACY_MODULE)
_planned_changes_path_impl = planned_changes_path
planned_changes_path = CallProxy('planned_changes_path', _planned_changes_path_impl, legacy_name=LEGACY_MODULE)
_save_planned_changes_impl = save_planned_changes
save_planned_changes = CallProxy('save_planned_changes', _save_planned_changes_impl, legacy_name=LEGACY_MODULE)
_live_answers_path_impl = live_answers_path
live_answers_path = CallProxy('live_answers_path', _live_answers_path_impl, legacy_name=LEGACY_MODULE)
_agent_log_path_impl = agent_log_path
agent_log_path = CallProxy('agent_log_path', _agent_log_path_impl, legacy_name=LEGACY_MODULE)
_agent_log_md_path_impl = agent_log_md_path
agent_log_md_path = CallProxy('agent_log_md_path', _agent_log_md_path_impl, legacy_name=LEGACY_MODULE)
_env_for_impl = env_for
env_for = CallProxy('env_for', _env_for_impl, legacy_name=LEGACY_MODULE)
_split_extra_context_impl = split_extra_context
split_extra_context = CallProxy('split_extra_context', _split_extra_context_impl, legacy_name=LEGACY_MODULE)
_args_for_impl = args_for
args_for = CallProxy('args_for', _args_for_impl, legacy_name=LEGACY_MODULE)
_launch_command_impl = launch_command
launch_command = CallProxy('launch_command', _launch_command_impl, legacy_name=LEGACY_MODULE)
__cmd_quote_arg_impl = _cmd_quote_arg
_cmd_quote_arg = CallProxy('_cmd_quote_arg', __cmd_quote_arg_impl, legacy_name=LEGACY_MODULE)
__cmd_command_line_impl = _cmd_command_line
_cmd_command_line = CallProxy('_cmd_command_line', __cmd_command_line_impl, legacy_name=LEGACY_MODULE)
__cmd_env_value_impl = _cmd_env_value
_cmd_env_value = CallProxy('_cmd_env_value', __cmd_env_value_impl, legacy_name=LEGACY_MODULE)
_preview_command_impl = preview_command
preview_command = CallProxy('preview_command', _preview_command_impl, legacy_name=LEGACY_MODULE)
_estimate_tokens_impl = estimate_tokens
estimate_tokens = CallProxy('estimate_tokens', _estimate_tokens_impl, legacy_name=LEGACY_MODULE)
_list_repo_files_impl = list_repo_files
list_repo_files = CallProxy('list_repo_files', _list_repo_files_impl, legacy_name=LEGACY_MODULE)
__read_capped_impl = _read_capped
_read_capped = CallProxy('_read_capped', __read_capped_impl, legacy_name=LEGACY_MODULE)
__mapped_visible_sources_impl = _mapped_visible_sources
_mapped_visible_sources = CallProxy('_mapped_visible_sources', __mapped_visible_sources_impl, legacy_name=LEGACY_MODULE)
__resolve_repo_rel_impl = _resolve_repo_rel
_resolve_repo_rel = CallProxy('_resolve_repo_rel', __resolve_repo_rel_impl, legacy_name=LEGACY_MODULE)
__preview_highlight_blocks_impl = _preview_highlight_blocks
_preview_highlight_blocks = CallProxy('_preview_highlight_blocks', __preview_highlight_blocks_impl, legacy_name=LEGACY_MODULE)
_build_input_preview_impl = build_input_preview
build_input_preview = CallProxy('build_input_preview', _build_input_preview_impl, legacy_name=LEGACY_MODULE)
__baseline_bytes_impl = _baseline_bytes
_baseline_bytes = CallProxy('_baseline_bytes', __baseline_bytes_impl, legacy_name=LEGACY_MODULE)
__current_bytes_impl = _current_bytes
_current_bytes = CallProxy('_current_bytes', __current_bytes_impl, legacy_name=LEGACY_MODULE)
__line_counts_impl = _line_counts
_line_counts = CallProxy('_line_counts', __line_counts_impl, legacy_name=LEGACY_MODULE)
_discover_changed_files_impl = discover_changed_files
discover_changed_files = CallProxy('discover_changed_files', _discover_changed_files_impl, legacy_name=LEGACY_MODULE)
_compute_diff_impl = compute_diff
compute_diff = CallProxy('compute_diff', _compute_diff_impl, legacy_name=LEGACY_MODULE)
__as_dict_impl = _as_dict
_as_dict = CallProxy('_as_dict', __as_dict_impl, legacy_name=LEGACY_MODULE)
__as_list_impl = _as_list
_as_list = CallProxy('_as_list', __as_list_impl, legacy_name=LEGACY_MODULE)
__safe_int_impl = _safe_int
_safe_int = CallProxy('_safe_int', __safe_int_impl, legacy_name=LEGACY_MODULE)
__safe_len_impl = _safe_len
_safe_len = CallProxy('_safe_len', __safe_len_impl, legacy_name=LEGACY_MODULE)
_summarize_run_result_impl = summarize_run_result
summarize_run_result = CallProxy('summarize_run_result', _summarize_run_result_impl, legacy_name=LEGACY_MODULE)
_answers_template_impl = answers_template
answers_template = CallProxy('answers_template', _answers_template_impl, legacy_name=LEGACY_MODULE)
_save_answers_impl = save_answers
save_answers = CallProxy('save_answers', _save_answers_impl, legacy_name=LEGACY_MODULE)
