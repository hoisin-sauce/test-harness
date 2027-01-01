"""Architecture guard: core harness code must not reference test scenarios.

Task-specific behavior belongs beside the task data under
``buildchain/longscope/<task>/`` (task.json metadata, tests, reference
material) or in benchmark/dev scripts; task-owned harness plugins are
forbidden (see the harness decoupling rules doc).  Core harness modules are discovered
from the runtime entrypoints and their local imports (including package
submodules); any mention of a task id or scenario-specific domain symbol fails
this test.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
TASKS_DIR = ROOT / "buildchain" / "longscope"

ENTRYPOINTS = [
    "longscope_task.py",
    "longscope_twoagent.py",
    "run_tasks.py",
    "run_all_e2e_tasks.py",
    "harness_gui.py",
    "gui_config.py",
    "design.py",
    "oracle.py",
    "outcome.py",
    "replay_journal.py",
    "replay_workspace.py",
    "resume_phase_from_checkpoint.py",
    "failure_replay.py",
    "run_journal.py",
    "workspace_guard.py",
    "edit_verifier.py",
    "generated_tests.py",
    "integrity.py",
    "mutation.py",
    "invariant_tests.py",
    "docs_builder.py",
    "model_policy.py",
    "prompt_context.py",
    "repo_index.py",
    "gate_workspace.py",
    "harness_paths.py",
]

EXPLICIT_SCENARIO_TOKENS = [
    "ResearchCache",
    "api_cache",
    "CachedResponse",
    "SOURCE_REGISTRY",
    "sources_by_kind",
    "register_source",
    "retry_counts",
    "RETRY_COUNTS",
    "RetryPolicy",
    "PAPER_SOURCES",
    "DATASET_SOURCES",
    "websearch_uses_its_own_backoff",
    "metrics_records_retries",
    "NoteStore",
    "BudgetService",
    "TransactionService",
    "rename_tag",
    "test_ls_visible",
    "whack26",
    "whack-26",
]

_GENERIC_NAMES = {
    "main", "run", "setup", "teardown", "fixture", "Path", "Store", "Note",
    "Account", "Budget", "Category", "Transaction", "Error", "Exception",
    "ValueError", "TypeError", "None", "True", "False", "Policy",
    "unrelated",
}


def test_all_harness_files_avoid_heldout_vocab_and_fixture_phrases():
    """Full-tree scan (comments/docstrings included) against held-out vocab."""
    harness = ROOT / "harness"
    vocab_path = ROOT / "buildchain" / "design_heldout_vocab.json"
    tokens: set[str] = set(EXPLICIT_SCENARIO_TOKENS)
    if vocab_path.is_file():
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        for key in ("packages", "symbols", "constants", "error_names",
                    "modules", "gold_test_names"):
            tokens.update(str(x) for x in vocab.get(key) or [])
    # Stdlib module names may legitimately appear in generic harness code even
    # when the same identifier is also used as a held-out symbol.
    tokens -= {t for t in tokens if t in sys.stdlib_module_names}
    phrases = (
        "H3 slugify", "Arabic-Indic", "window*index",
        "denied-call quota", "zero totals are not dropped",
        "summed amounts equal a zero", "floor/clamp/fallback",
        "ordered sequence/index clamping", "pinned fields",
        "RETRYABLE(", "start <= end", "ragged-row", "pair-arity",
    )
    offenders: list[tuple[str, list[str]]] = []
    for path in sorted(harness.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hits: list[str] = []
        for tok in sorted(tokens):
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(tok)}"
                         rf"(?![A-Za-z0-9_])", text):
                hits.append(tok)
        low = text.lower()
        for phrase in phrases:
            if phrase.lower() in low:
                hits.append(phrase)
        if hits:
            offenders.append((str(path.relative_to(ROOT)), sorted(set(hits))))
    assert not offenders, f"held-out vocabulary/phrases in harness: {offenders}"


def _module_files(mod: str) -> list[Path]:
    """Resolve an absolute module name to source paths.

    Core harness modules live under the repository-root ``harness/`` package;
    legacy facade and service modules remain flat under ``tools/``.
    """
    rel = mod.replace(".", "/")
    for base in (ROOT, TOOLS):
        py = base / f"{rel}.py"
        if py.is_file():
            return [py]
        pkg = base / rel
        if pkg.is_dir():
            return [p for p in sorted(pkg.rglob("*.py"))
                    if "__pycache__" not in p.parts]
    return []


def _harness_files() -> list[Path]:
    seen: set[Path] = set()
    stack = [TOOLS / name for name in ENTRYPOINTS]
    while stack:
        p = stack.pop()
        if p in seen or not p.is_file():
            continue
        seen.add(p)
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        found: list[Path] = []
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif (isinstance(node, ast.ImportFrom) and node.level == 0
                  and node.module):
                mods = [node.module]
            for mod in mods:
                # Also resolve parent packages (e.g. from harness.config).
                parts = mod.split(".")
                for i in range(1, len(parts) + 1):
                    found.extend(_module_files(".".join(parts[:i])))
        for path in found:
            if path not in seen:
                stack.append(path)
    return sorted(seen)


def _task_dirs() -> list[Path]:
    if not TASKS_DIR.is_dir():
        return []
    return sorted(p for p in TASKS_DIR.iterdir()
                  if p.is_dir() and (p / "task.json").is_file())


def _scenario_tokens() -> set[str]:
    tokens = set(EXPLICIT_SCENARIO_TOKENS)
    for td in _task_dirs():
        tokens.add(td.name)
        try:
            task = json.loads((td / "task.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            task = {}
        repo = str(task.get("repo") or "").strip()
        if repo:
            tokens.add(repo)
            tokens.add(Path(repo).name)
        pkg = str(task.get("package") or "").strip()
        if pkg and pkg not in {"notes", "ledger"}:
            tokens.add(pkg)
        plugin = td / str(task.get("harness_plugin") or "harness_plugin.py")
        if plugin.is_file():
            try:
                ptree = ast.parse(plugin.read_text(encoding="utf-8",
                                                     errors="replace"))
                for node in ptree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        nm = node.name
                        if (nm not in {"gate_fixes", "oracle_fixes",
                                       "_api_fn", "_journal_change",
                                       "_add_import_name",
                                       "_oracle_source_contract"}
                                and not nm.startswith("__")):
                            tokens.add(nm)
                    elif isinstance(node, ast.Assign):
                        for t in node.targets:
                            if (isinstance(t, ast.Name)
                                    and not t.id.startswith("_")
                                    and len(t.id) >= 5):
                                tokens.add(t.id)
            except SyntaxError:
                pass
        for sub in ("visible", "hidden"):
            sdir = td / sub
            if not sdir.is_dir():
                continue
            for py in sorted(sdir.rglob("*.py")):
                try:
                    vt = ast.parse(py.read_text(encoding="utf-8",
                                                  errors="replace"))
                except SyntaxError:
                    continue
                for node in ast.walk(vt):
                    if isinstance(node, ast.ClassDef):
                        if (len(node.name) >= 4
                                and node.name not in _GENERIC_NAMES):
                            tokens.add(node.name)
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        nm = node.name
                        if (not nm.startswith("test_") and len(nm) >= 5
                                and nm not in _GENERIC_NAMES
                                and not nm.startswith("_")):
                            tokens.add(nm)
    fixture_dir = TOOLS / "failure_fixtures"
    if fixture_dir.is_dir():
        for fp in sorted(fixture_dir.glob("*.json")):
            try:
                fx = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, ValueError):
                continue
            for rel, content in (fx.get("files") or {}).items():
                if not str(rel).endswith(".py"):
                    continue
                text = str(content)
                try:
                    ft = ast.parse(text)
                except SyntaxError:
                    continue
                for node in ast.walk(ft):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                         ast.ClassDef)):
                        nm = node.name
                        if (len(nm) >= 5 and nm not in _GENERIC_NAMES
                                and not nm.startswith("_")):
                            tokens.add(nm)
                for nm in re.findall(r"\b[A-Z][A-Z0-9_]{4,}\b", text):
                    if nm not in _GENERIC_NAMES:
                        tokens.add(nm)
    return {t for t in tokens if len(t) >= 3}


def test_core_harness_has_no_benchmark_scenario_references():
    files = _harness_files()
    assert files, "no harness modules discovered"
    tokens = _scenario_tokens()
    patterns = [
        (tok, re.compile(r"(?<![A-Za-z0-9_])" + re.escape(tok)
                         + r"(?![A-Za-z0-9_])"))
        for tok in sorted(tokens)
    ]
    violations: list[str] = []
    for p in files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        for tok, rx in patterns:
            for m in rx.finditer(txt):
                ln = txt.count("\n", 0, m.start()) + 1
                line = txt.splitlines()[ln - 1].strip()[:160]
                violations.append(f"{p.name}:{ln}: scenario reference "
                                  f"{tok!r}: {line}")
    assert not violations, (
        "core harness references benchmark scenarios; move task-specific "
        "logic to buildchain/longscope/<task>/ or task metadata:\n"
        + "\n".join(violations[:40]))


def test_task_plugins_are_forbidden():
    import longscope_task as lt
    offenders = []
    for td in _task_dirs():
        try:
            task = json.loads((td / "task.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            continue
        if task.get("harness_plugin"):
            offenders.append((td.name, "metadata"))
        if (td / "harness_plugin.py").exists():
            offenders.append((td.name, "file"))
    assert not offenders, (
        "task-specific harness plugins are not allowed; "
        "keep all fixes generic in tools/: " + repr(offenders))
