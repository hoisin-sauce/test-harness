"""Guardrails for new-agent onboarding documentation consistency."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
DOCS = ROOT / "docs"
PLANS = DOCS / "plans"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _doc_files() -> list[Path]:
    if not DOCS.is_dir():
        return []
    return sorted(p for p in DOCS.rglob("*.md") if p.is_file())


def test_onboarding_document_is_central_and_links_canonical_docs():
    onboarding = DOCS / "ONBOARDING.md"
    assert onboarding.is_file()
    text = _read(onboarding)
    for needle in (
        "AGENTS.md", "docs/CODE_QUALITY.md", "docs/TASK_RUN_CLI.md",
        "tools/run_tasks.py", "run_cpu_checks.py",
        "test_harness_purity.py", "quality_ratchet.py", "task_lint.py",
        "gpuq", "git status",
    ):
        assert needle in text, f"docs/ONBOARDING.md missing {needle!r}"
    # Quickstart must point first-time agents at canonical docs before legacy
    # history/research material.
    assert text.index("ONBOARDING.md") < text.index("HARNESS_MISTAKES.md")
    assert text.index("AGENTS.md") < text.index("HARNESS_REFACTOR_PLAN.md")


def test_every_project_doc_links_back_to_onboarding():
    root_docs = sorted(ROOT.glob("*.md"))
    assert root_docs
    missing = [p.relative_to(ROOT).as_posix() for p in root_docs
               if "ONBOARDING.md" not in _read(p)]
    assert not missing, f"root docs missing onboarding pointer: {missing}"
    docs = _doc_files()
    assert docs
    missing = [p.relative_to(ROOT).as_posix() for p in docs
               if "ONBOARDING.md" not in _read(p)]
    assert not missing, f"docs missing onboarding pointer: {missing}"
    for rel in ("AGENTS.md", "README.md", "docs/CODE_QUALITY.md",
                "docs/tools/README.md", "docs/HARNESS_DECOUPLING.md",
                "docs/HARNESS_IMPROVEMENT.md",
                "docs/plans/HARNESS_REFACTOR_PLAN.md", "docs/HARNESS_MISTAKES.md",
                "docs/plans/HARNESS_HARDENING_PLAN.md",
                "docs/plans/HARNESS_REVIEW_AGENT_INSTRUCTIONS.md",
                "docs/plans/PROFILE.md", "docs/plans/MODELS.md",
                "docs/plans/RESULTS.md", "docs/plans/PLAN.md",
                "docs/plans/STQ_PORT.md", "docs/plans/ADVICE_VALIDATION.md",
                "docs/plans/HADRIAN_KERNELS_REVIEW.md",
                "docs/plans/HADRIAN_LABS_REVIEW.md"):
        assert (ROOT / rel).is_file(), rel
        assert "ONBOARDING.md" in _read(ROOT / rel), rel


def test_canonical_docs_agree_on_current_layout_and_cli():
    for name in ("docs/ONBOARDING.md", "AGENTS.md", "docs/CODE_QUALITY.md",
                 "README.md", "docs/tools/README.md"):
        text = _read(ROOT / name)
        assert "harness/" in text, name
        assert "tools/run_tasks.py" in text or "run_tasks.py" in text, name
        assert "tools/run_cpu_checks.py" in text or "run_cpu_checks.py" in text, name
    quality = _read(ROOT / "docs/CODE_QUALITY.md")
    assert "repository root/" in quality
    assert "harness/                      # maintained package implementation" in quality
    assert "tools/harness/" not in quality
    assert "tools\\harness\\" not in quality
    assert "ONBOARDING.md" in quality.split("## 7. Canonical reading order", 1)[1][:400]


def test_docs_have_no_stale_nested_harness_paths_or_old_ratchet_hacks():
    paths = list(ROOT.glob("*.md")) + list(TOOLS.glob("*.md")) + _doc_files()
    if (ROOT / "buildchain").is_dir():
        paths += [p for p in (ROOT / "buildchain").glob("*.md")
                  if not p.name.startswith("resume-")
                  and not p.name.endswith(".agent_log.md")]
    offenders: list[str] = []
    for path in sorted(set(paths)):
        if path.name.startswith("resume-") or path.name.endswith(".agent_log.md"):
            continue
        text = _read(path)
        rel = path.relative_to(ROOT).as_posix()
        if "tools/harness/" in text or "tools\\harness\\" in text:
            offenders.append(f"{rel}: stale nested harness path")
        if "sys.path.insert(0,'tools'); from harness.quality_ratchet" in text:
            offenders.append(f"{rel}: stale sys.path ratchet command")
    assert not offenders, offenders


def test_project_docs_have_onboarding_banner_when_present():
    for path in _doc_files():
        if path.name == "ONBOARDING.md":
            continue
        text = _read(path)
        assert "ONBOARDING.md" in text[:1200], path.relative_to(ROOT).as_posix()


def test_project_documentation_is_grouped_under_docs():
    assert DOCS.is_dir()
    assert PLANS.is_dir()
    assert any(PLANS.glob("*.md"))
    assert sorted(p.name for p in ROOT.glob("*.md")) == ["AGENTS.md", "README.md"]
    for rel in ("README.md", "AGENTS.md", "docs/ONBOARDING.md"):
        assert "docs/plans/" in _read(ROOT / rel), rel
    assert not (ROOT / "buildchain" / "plans").exists()
    stray = [p.name for p in (ROOT / "buildchain").glob("*.md")
             if not p.name.startswith("resume-")
             and not p.name.endswith(".agent_log.md")]
    assert not stray, f"project docs should live under docs/: {stray}"
