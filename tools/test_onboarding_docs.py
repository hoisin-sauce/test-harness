"""Guardrails for new-agent onboarding documentation consistency."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def test_onboarding_document_is_central_and_links_canonical_docs():
    onboarding = ROOT / "ONBOARDING.md"
    assert onboarding.is_file()
    text = _read(onboarding)
    for needle in (
        "AGENTS.md", "CODE_QUALITY.md", "TASK_RUN_CLI.md",
        "tools/run_tasks.py", "run_cpu_checks.py",
        "test_harness_purity.py", "quality_ratchet.py", "task_lint.py",
        "gpuq", "git status",
    ):
        assert needle in text, f"ONBOARDING.md missing {needle!r}"
    # Quickstart must point first-time agents at canonical docs before legacy
    # history/research material.
    assert text.index("ONBOARDING.md") < text.index("HARNESS_MISTAKES.md")
    assert text.index("AGENTS.md") < text.index("HARNESS_REFACTOR_PLAN.md")


def test_every_root_doc_links_back_to_onboarding():
    docs = sorted(ROOT.glob("*.md"))
    assert docs
    missing = [p.name for p in docs if "ONBOARDING.md" not in _read(p)]
    assert not missing, f"root docs missing onboarding pointer: {missing}"
    for name in ("AGENTS.md", "CODE_QUALITY.md", "README.md",
                 "HARNESS_DECOUPLING.md", "HARNESS_IMPROVEMENT.md",
                 "HARNESS_REFACTOR_PLAN.md", "HARNESS_MISTAKES.md",
                 "HARNESS_HARDENING_PLAN.md", "HARNESS_REVIEW_AGENT_INSTRUCTIONS.md",
                 "PROFILE.md", "MODELS.md", "RESULTS.md", "PLAN.md",
                 "STQ_PORT.md", "ADVICE_VALIDATION.md",
                 "HADRIAN_KERNELS_REVIEW.md", "HADRIAN_LABS_REVIEW.md"):
        assert (ROOT / name).is_file(), name
        assert "ONBOARDING.md" in _read(ROOT / name), name


def test_canonical_docs_agree_on_current_layout_and_cli():
    for name in ("ONBOARDING.md", "AGENTS.md", "CODE_QUALITY.md",
                 "README.md", "tools/README.md"):
        text = _read(ROOT / name)
        assert "harness/" in text, name
        assert "tools/run_tasks.py" in text or "run_tasks.py" in text, name
        assert "tools/run_cpu_checks.py" in text or "run_cpu_checks.py" in text, name
    quality = _read(ROOT / "CODE_QUALITY.md")
    assert "repository root/" in quality
    assert "harness/                      # maintained package implementation" in quality
    assert "tools/harness/" not in quality
    assert "tools\\harness\\" not in quality
    assert "ONBOARDING.md" in quality.split("## 7. Canonical reading order", 1)[1][:400]


def test_docs_have_no_stale_nested_harness_paths_or_old_ratchet_hacks():
    roots = [ROOT]
    roots.append(TOOLS)
    if (ROOT / "buildchain").is_dir():
        roots.append(ROOT / "buildchain")
    if (ROOT / "buildchain" / "plans").is_dir():
        roots.append(ROOT / "buildchain" / "plans")
    offenders: list[str] = []
    for base in roots:
        for path in sorted(base.glob("*.md")):
            if path.name.startswith("resume-") or path.name.endswith(".agent_log.md"):
                continue
            text = _read(path)
            rel = path.relative_to(ROOT).as_posix()
            if "tools/harness/" in text or "tools\\harness\\" in text:
                offenders.append(f"{rel}: stale nested harness path")
            if "sys.path.insert(0,'tools'); from harness.quality_ratchet" in text:
                offenders.append(f"{rel}: stale sys.path ratchet command")
    assert not offenders, offenders


def test_existing_subsystem_docs_have_onboarding_banner_when_present():
    buildchain = ROOT / "buildchain"
    if not buildchain.is_dir():
        return
    roots = [buildchain]
    plans = buildchain / "plans"
    if plans.is_dir():
        roots.append(plans)
    for base in roots:
        for path in sorted(base.glob("*.md")):
            if path.name.startswith("resume-") or path.name.endswith(".agent_log.md"):
                continue
            if not path.is_file():
                continue
            text = _read(path)
            assert "ONBOARDING.md" in text[:1200], path.relative_to(ROOT).as_posix()


def test_planning_docs_are_grouped_under_buildchain_plans():
    plans = ROOT / "buildchain" / "plans"
    assert plans.is_dir()
    assert any(plans.glob("*.md"))
    for name in ("README.md", "AGENTS.md", "ONBOARDING.md"):
        assert "buildchain/plans/" in _read(ROOT / name), name
    stray = [p.name for p in (ROOT / "buildchain").glob("*.md")
             if "PLAN" in p.name.upper()]
    assert not stray, f"planning docs should live under buildchain/plans/: {stray}"
