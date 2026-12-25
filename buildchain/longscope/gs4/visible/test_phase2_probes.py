import numpy as np
import pandas as pd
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
