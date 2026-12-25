import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from whack26.model_search.fit import (
    fit_model, FitError, apply_target_transform, inverse_target_transform,
    _feature_transform,
)
from whack26.model_search.types import ModelSpec


def test_log_transform_contract():
    vals = np.array([1.0, 2.0, 4.0, 8.0])
    t = apply_target_transform(vals, "log")
    assert np.allclose(t, np.log(vals))
    assert np.allclose(inverse_target_transform(t, "log"), vals)
    assert np.all(np.isfinite(inverse_target_transform(np.array([-1000.0, 1000.0]), "log")))
    for bad in (np.array([0.0, 1.0]), np.array([-1.0, 2.0]), np.array([1.0, np.nan])):
        with pytest.raises(FitError):
            apply_target_transform(bad, "log")
    with pytest.raises(FitError):
        apply_target_transform(vals, "bogus")
    with pytest.raises(FitError):
        inverse_target_transform(t, "bogus")
    with pytest.raises(FitError):
        _feature_transform(np.array([1.0]), "bogus")
    feat = _feature_transform(np.array([-2.0, 0.0, 2.0]), "log")
    assert np.all(np.isfinite(feat))
    assert np.allclose(_feature_transform(np.array([1.0, 4.0]), "log"),
                       np.log(np.array([1.0, 4.0])))
    frame = pd.DataFrame({
        "x": np.array([1., 2., 4., 8., 16., 32., 64., 128., 256., 512.]),
        "y": np.array([2., 4., 8., 16., 32., 64., 128., 256., 512., 1024.]),
    })
    spec = ModelSpec(family="linear", features=["x"], target_kind="continuous",
                     target_transform="log")
    model = fit_model(spec, frame, "y")
    pred = model.predict(frame)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0)
    with pytest.raises(FitError):
        fit_model(spec, frame.assign(y=np.array([0., 1., 2., 3., 4., 5., 6., 7., 8., 9.])), "y")
    # feature transform on a model
    fspec = ModelSpec(family="linear", features=["x"], target_kind="continuous",
                      feature_transforms={"x": "log"})
    fmodel = fit_model(fspec, frame, "y")
    assert np.all(np.isfinite(fmodel.predict(frame)))
    with pytest.raises(ValidationError):
        ModelSpec(family="linear", features=["x"], target_transform="bogus")
    # existing transforms stay unchanged
    assert np.allclose(apply_target_transform(vals, "none"), vals)
    assert np.allclose(apply_target_transform(vals, "log1p"), np.log1p(vals))
    assert np.allclose(inverse_target_transform(apply_target_transform(vals, "sqrt"), "sqrt"), vals)
    assert np.allclose(_feature_transform(np.array([-1.0, 4.0]), "log1p"), np.log1p(np.array([0.0, 4.0])))


def test_phase1_log_transform_edges_and_existing_errors():
    from whack26.model_search.fit import (
        fit_model, FitError, apply_target_transform,
        inverse_target_transform, _feature_transform,
    )
    from whack26.model_search.types import ModelSpec
    vals = np.array([1.0, 2.0, 4.0])
    assert apply_target_transform(np.array([]), "log").shape == (0,)
    assert np.all(np.isfinite(inverse_target_transform(np.array([-1e6, 1e6]), "log")))
    for transform, bad in (("log1p", np.array([-1.0, 0.0])),
                           ("sqrt", np.array([-1.0, 2.0]))):
        with pytest.raises(FitError):
            apply_target_transform(bad, transform)
    for fn in (apply_target_transform, inverse_target_transform, _feature_transform):
        with pytest.raises(FitError):
            fn(vals, "bogus")
    frame = pd.DataFrame({
        "x": np.array([1., 2., 4., 8., 16., 32., 64., 128., 256., 512.]),
        "y": np.array([2., 4., 8., 16., 32., 64., 128., 256., 512., 1024.]),
    })
    spec = ModelSpec(family="linear", features=["x"], target_kind="continuous",
                     target_transform="log")
    with pytest.raises(FitError):
        fit_model(spec, frame.assign(y=np.array([0., 1., 2., 4., 8., 16., 32., 64., 128., 256.])), "y")
    fspec = ModelSpec(family="linear", features=["x"], target_kind="continuous",
                      feature_transforms={"x": "log"})
    assert np.all(np.all(np.isfinite(fit_model(fspec, frame, "y").predict(frame))))
