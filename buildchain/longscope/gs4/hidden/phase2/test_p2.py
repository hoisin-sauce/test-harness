import numpy as np
import pandas as pd
import pytest
from whack26.model_search.candidates import generate_candidates
from whack26.model_search.fit import fit_model, FitError
from whack26.model_search.report import _feature_label
from whack26.model_search.types import ModelCandidate
from whack26.research.to_model import ResearchModelSpec


def test_log_candidates_positive_only_and_safe():
    rng = np.random.default_rng(4)
    n = 60
    pos = pd.DataFrame({
        "x": rng.uniform(1, 100, n),
        "z": rng.uniform(1, 10, n),
        "y": np.exp(0.3 + 0.2 * np.log(1 + rng.uniform(1, 100, n))),
    })
    specs = generate_candidates(target="y", target_kind="continuous",
                                features=["x", "z"],
                                feature_kinds={"x": "numeric", "z": "numeric"},
                                frame=pos, max_candidates=100)
    specs2 = generate_candidates(target="y", target_kind="continuous",
                                 features=["x", "z"],
                                 feature_kinds={"x": "numeric", "z": "numeric"},
                                 frame=pos, max_candidates=100)
    assert specs == specs2  # deterministic generation
    assert len(specs) == len({repr(s) for s in specs})
    log_specs = [s for s in specs if s.family == "linear" and s.target_transform == "log"]
    assert log_specs
    for s in specs:
        try:
            m = fit_model(s, pos, "y")
            assert np.all(np.isfinite(m.predict(pos)))
        except FitError:
            pass
    for s in log_specs:
        m = fit_model(s, pos, "y")
        assert np.all(np.isfinite(m.predict(pos)))
    label = _feature_label(ModelCandidate(spec=log_specs[0]))
    assert "(y log)" in label
    # zero/negative/zero-variance target: log candidate must be omitted
    zero = pos.assign(y=np.floor(rng.uniform(0, 5, n)))
    specs0 = generate_candidates(target="y", target_kind="continuous",
                                 features=["x", "z"],
                                 feature_kinds={"x": "numeric", "z": "numeric"},
                                 frame=zero, max_candidates=100)
    assert specs0 and not any(s.target_transform == "log" for s in specs0)
    for s in specs0:
        try:
            fit_model(s, zero, "y")
        except FitError:
            pass
    neg = pos.assign(y=pos["y"] - pos["y"].mean())
    specs_neg = generate_candidates(target="y", target_kind="continuous",
                                    features=["x", "z"],
                                    feature_kinds={"x": "numeric", "z": "numeric"},
                                    frame=neg, max_candidates=100)
    assert specs_neg and not any(s.target_transform == "log" for s in specs_neg)
    # a single zero is enough to reject the log target transform
    one_zero = pos.copy()
    one_zero.loc[0, "y"] = 0.0
    specs_one = generate_candidates(target="y", target_kind="continuous",
                                    features=["x", "z"],
                                    feature_kinds={"x": "numeric", "z": "numeric"},
                                    frame=one_zero, max_candidates=100)
    assert not any(s.target_transform == "log" for s in specs_one)
    r = ResearchModelSpec(document_id="d1", family="linear", outcome="y",
                          predictors=["x"], target_transform="log",
                          evidence="log model", mapped_columns=["x"])
    assert r.target_transform == "log"


def test_phase2_candidates_nan_zero_negative_and_defaults():
    from whack26.model_search.candidates import generate_candidates
    from whack26.model_search.fit import fit_model, FitError
    rng = np.random.default_rng(5); n = 50
    pos = pd.DataFrame({
        "x": rng.uniform(1, 20, n), "z": rng.uniform(1, 10, n),
        "y": np.exp(0.2 + 0.1 * rng.uniform(1, 50, n)),
    })
    for mutated in (
        pos.assign(y=np.where(np.arange(n) == 0, 0.0, pos["y"])),
        pos.assign(y=np.where(np.arange(n) == 0, -1.0, pos["y"])),
    ):
        specs = generate_candidates(target="y", target_kind="continuous",
                                    features=["x", "z"],
                                    feature_kinds={"x": "numeric", "z": "numeric"},
                                    frame=mutated, max_candidates=100)
        assert specs and not any(s.target_transform == "log" for s in specs)
    specs_ok = generate_candidates(target="y", target_kind="continuous",
                                   features=["x", "z"],
                                   feature_kinds={"x": "numeric", "z": "numeric"},
                                   frame=pos, max_candidates=100)
    assert len(specs_ok) == len({repr(s) for s in specs_ok})
    for s in specs_ok:
        try:
            fit_model(s, pos, "y")
        except FitError:
            pass


# ---------------------------------------------------------------------------
# Expanded phase 2 coverage: candidates, report labels, to_model extraction
# ---------------------------------------------------------------------------


def _phase2_positive_frame(seed=7, n=50):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1.0, 100.0, n)
    z = rng.uniform(1.0, 10.0, n)
    y = np.exp(0.3 + 0.2 * np.log(1.0 + rng.uniform(1.0, 100.0, n)))
    return pd.DataFrame({"x": x, "z": z, "y": y})


_CANDIDATE_POSITIVITY_CASES = [
    ("continuous_positive", "continuous", None),
    ("time_series_positive", "time_series", None),
    ("tiny_positive", "continuous", "tiny"),
    ("one_zero", "continuous", "zero"),
    ("one_negative", "continuous", "negative"),
    ("nan_inf_positive", "continuous", "nonfinite"),
    ("binary", "binary", "binary"),
]


@pytest.mark.parametrize("case_name,target_kind,mutation", _CANDIDATE_POSITIVITY_CASES)
def test_candidate_log_target_availability_branches(case_name, target_kind, mutation):
    frame = _phase2_positive_frame(seed=11)
    if mutation == "tiny":
        frame = frame.assign(y=frame["y"] * 1e-12)
    elif mutation == "zero":
        frame.loc[0, "y"] = 0.0
    elif mutation == "negative":
        frame.loc[0, "y"] = -1.0
    elif mutation == "nonfinite":
        frame.loc[0, "y"] = np.nan
        frame.loc[1, "y"] = np.inf
    elif mutation == "binary":
        frame = frame.assign(y=np.arange(len(frame)) % 2)
    specs = generate_candidates(
        target="y",
        target_kind=target_kind,
        features=["x", "z"],
        feature_kinds={"x": "numeric", "z": "numeric"},
        frame=frame,
        max_candidates=100,
    )
    log_specs = [s for s in specs if s.target_transform == "log"]
    expect_log = case_name not in ("one_zero", "one_negative", "binary")
    assert bool(log_specs) is expect_log
    assert specs and specs[0].family == "baseline"
    assert len(specs) == len({repr(s) for s in specs})


@pytest.mark.parametrize(
    "target_kind,extra_kwargs",
    [
        ("continuous", {}),
        (
            "count",
            {
                "features": ["x", "z", "c"],
                "feature_kinds": {
                    "x": "numeric",
                    "z": "numeric",
                    "c": "categorical",
                },
            },
        ),
    ],
)
def test_candidate_log_specs_deterministic_and_fit_safely(target_kind, extra_kwargs):
    frame = _phase2_positive_frame(seed=13)
    frame["c"] = np.where(np.arange(len(frame)) % 2 == 0, "a", "b")
    kwargs = {
        "target": "y",
        "target_kind": target_kind,
        "features": ["x", "z"],
        "feature_kinds": {"x": "numeric", "z": "numeric"},
        "frame": frame,
        "max_candidates": 100,
    }
    kwargs.update(extra_kwargs)
    specs = generate_candidates(**kwargs)
    specs_again = generate_candidates(**kwargs)
    assert specs == specs_again
    assert len(specs) == len({repr(s) for s in specs})
    log_specs = [s for s in specs if s.target_transform == "log"]
    assert log_specs and all(s.family == "linear" for s in log_specs)
    for spec in log_specs:
        model = fit_model(spec, frame, "y")
        pred = model.predict(frame)
        assert np.all(np.isfinite(pred)) and np.all(pred > 0)


def test_candidate_cap_keeps_baseline_first_and_deduplicated():
    frame = _phase2_positive_frame(seed=17)
    specs = generate_candidates(
        target="y",
        target_kind="continuous",
        features=["x", "z"],
        feature_kinds={"x": "numeric", "z": "numeric"},
        frame=frame,
        max_candidates=3,
    )
    assert len(specs) == 3
    assert specs[0].family == "baseline"
    assert len(specs) == len({repr(s) for s in specs})


def test_candidate_generation_without_features_is_baseline_only():
    frame = _phase2_positive_frame(seed=19)
    specs = generate_candidates(
        target="y",
        target_kind="continuous",
        features=[],
        feature_kinds={},
        frame=frame,
        max_candidates=100,
    )
    assert [s.family for s in specs] == ["baseline"]
    assert not any(s.target_transform == "log" for s in specs)


@pytest.mark.parametrize("failing", [False, True])
def test_fit_and_score_isolates_candidate_fit_errors(failing):
    from types import SimpleNamespace

    from whack26.model_search.pipeline import _fit_and_score
    from whack26.model_search.types import ModelSpec

    frame = _phase2_positive_frame(seed=23, n=16)
    if failing:
        frame.loc[0, "y"] = 0.0
    spec = ModelSpec(
        family="linear",
        features=["x"],
        target_kind="continuous",
        target_transform="log",
    )
    splits = SimpleNamespace(
        splits=[
            SimpleNamespace(
                fold=0,
                train_index=np.arange(0, 12),
                test_index=np.arange(12, 16),
            )
        ]
    )
    candidate, warnings = _fit_and_score(spec, frame, "y", splits, "continuous")
    if failing:
        assert candidate is None
        assert any(
            "candidate_failed" in warning and "FitError" in warning
            for warning in warnings
        )
    else:
        assert candidate is not None
        assert not warnings
        assert candidate.spec.target_transform == "log"


@pytest.mark.parametrize(
    "features,interactions,transform,expected",
    [
        ([], [], "log", "—"),
        (["x"], [], "none", "x"),
        (["x"], [], "log", "x (y log)"),
        (
            ["x", "z"],
            [("x", "z")],
            "log",
            "x, z; x×z (y log)",
        ),
    ],
)
def test_report_feature_label_log_variants(features, interactions, transform, expected):
    from whack26.model_search.types import ModelSpec

    spec = ModelSpec(
        family="linear",
        features=features,
        interactions=interactions,
        target_transform=transform,
    )
    candidate = ModelCandidate(spec=spec)
    assert _feature_label(candidate) == expected


def test_report_markdown_and_payload_render_log_transform():
    from whack26.model_search.report import render_markdown, report_payload
    from whack26.model_search.types import ModelSearchResult, ModelSpec

    spec = ModelSpec(
        family="linear",
        features=["x"],
        target_kind="continuous",
        target_transform="log",
    )
    candidate = ModelCandidate(
        spec=spec,
        metrics={"r2": 0.5},
        rank=1,
        selected=True,
    )
    result = ModelSearchResult(
        target_kind="continuous",
        candidates=[candidate],
        selected=candidate,
        metric="r2",
    )
    markdown = render_markdown(result)
    assert "(y log)" in markdown
    payload = report_payload(result)
    assert payload["selected"]["spec"]["target_transform"] == "log"


def test_to_model_schema_exposes_log_transform_for_extraction():
    from whack26.research import to_model

    model_props = to_model.RESEARCH_MODEL_SCHEMA["properties"]["models"]["items"][
        "properties"
    ]
    assert "log" in model_props["target_transform"]["enum"]
    feature_enum = model_props["feature_transforms"]["items"]["properties"]["transform"][
        "enum"
    ]
    assert "log" in feature_enum


def test_research_model_spec_accepts_log_transform_roundtrip():
    spec = ResearchModelSpec(
        document_id="d2",
        family="linear_model",
        outcome="y",
        predictors=["x"],
        target_transform="log",
        feature_transforms={"x": "log"},
        evidence="log model evidence",
        mapped_columns=["x"],
    )
    assert spec.target_transform == "log"
    assert spec.feature_transforms == {"x": "log"}
    restored = ResearchModelSpec.model_validate(spec.model_dump())
    assert restored.target_transform == "log"
