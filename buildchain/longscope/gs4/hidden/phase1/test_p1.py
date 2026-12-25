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

# ---------------------------------------------------------------------------
# Expanded phase 1 coverage: log target/feature transforms, validation, fit
# ---------------------------------------------------------------------------

_LOG_ACCEPT_CASES = [
    [1.0],
    [1.0, 2.0, 4.0, 8.0],
    [0.5, 1.0, 1e-6, 1e6],
    [],
]

_LOG_REJECT_CASES = [
    [0.0, 1.0],
    [-1e-9, 2.0],
    [1.0, 2.0, 0.0],
    [-1.0, -2.0],
    [1.0, -1e-9],
]


@pytest.mark.parametrize("values", _LOG_ACCEPT_CASES)
def test_log_target_transform_accepts_positive(values):
    arr = np.asarray(values, dtype=float)
    out = apply_target_transform(arr, "log")
    assert out.shape == arr.shape
    assert np.all(np.isfinite(out))
    assert np.allclose(out, np.log(arr))


@pytest.mark.parametrize("values", _LOG_REJECT_CASES)
def test_log_target_transform_rejects_nonpositive(values):
    with pytest.raises(FitError):
        apply_target_transform(np.asarray(values, dtype=float), "log")


@pytest.mark.parametrize(
    "transform,bad_value",
    [
        ("log", np.nan),
        ("log", np.inf),
        ("log1p", np.nan),
        ("log1p", np.inf),
        ("sqrt", np.nan),
        ("sqrt", -np.inf),
    ],
)
def test_target_transforms_reject_nonfinite(transform, bad_value):
    with pytest.raises(FitError):
        apply_target_transform(np.array([1.0, bad_value]), transform)


@pytest.mark.parametrize(
    "transform,values,ok",
    [
        ("log", [1e-12], True),
        ("log", [0.0], False),
        ("log", [-1e-12], False),
        ("log1p", [-0.999], True),
        ("log1p", [-1.0], False),
        ("sqrt", [0.0], True),
        ("sqrt", [-1e-12], False),
    ],
)
def test_target_transform_domain_boundaries(transform, values, ok):
    arr = np.asarray(values, dtype=float)
    if ok:
        out = apply_target_transform(arr, transform)
        assert np.all(np.isfinite(out))
    else:
        with pytest.raises(FitError):
            apply_target_transform(arr, transform)


@pytest.mark.parametrize(
    "transform,values,expected",
    [
        ("none", [-2.0, 0.0, 3.0], [-2.0, 0.0, 3.0]),
        ("log1p", [-0.5, 0.0, 1.0, 4.0], np.log1p([-0.5, 0.0, 1.0, 4.0])),
        ("sqrt", [0.0, 1.0, 4.0, 9.0], np.sqrt([0.0, 1.0, 4.0, 9.0])),
    ],
)
def test_existing_target_transforms_unchanged(transform, values, expected):
    arr = np.asarray(values, dtype=float)
    out = apply_target_transform(arr, transform)
    assert np.allclose(out, np.asarray(expected, dtype=float))


@pytest.mark.parametrize(
    "transform,values",
    [
        ("none", [-2.0, 0.0, 3.0]),
        ("log1p", [0.0, 1.0, 5.0]),
        ("sqrt", [0.0, 1.0, 4.0, 9.0]),
        ("log", [0.5, 1.0, 3.0, 9.0]),
    ],
)
def test_inverse_target_transform_roundtrip(transform, values):
    arr = np.asarray(values, dtype=float)
    transformed = apply_target_transform(arr, transform)
    restored = inverse_target_transform(transformed, transform)
    assert np.allclose(restored, arr)


@pytest.mark.parametrize(
    "transform,values",
    [
        ("log", [-1e9, 0.0, 1e9, np.inf, -np.inf]),
        ("log1p", [-1e9, 0.0, 1e9, np.inf, -np.inf]),
        ("sqrt", [-1e9, 0.0, 1e9, 1e200]),
    ],
)
def test_inverse_target_transform_clips_to_finite(transform, values):
    out = inverse_target_transform(np.asarray(values, dtype=float), transform)
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("transform", ["bogus", "LOG"])
def test_unknown_transform_names_raise_across_helpers(transform):
    vals = np.array([1.0, 2.0, 4.0])
    with pytest.raises(FitError):
        apply_target_transform(vals, transform)
    with pytest.raises(FitError):
        inverse_target_transform(vals, transform)
    with pytest.raises(FitError):
        _feature_transform(vals, transform)


@pytest.mark.parametrize(
    "values",
    [
        [-2.0, 0.0, 2.0],
        [1.0, 4.0, 16.0],
        [0.0],
        [-np.inf, 1e-15, 100.0],
    ],
)
def test_feature_transform_log_floor(values):
    arr = np.asarray(values, dtype=float)
    out = _feature_transform(arr, "log")
    expected = np.log(np.maximum(arr, 1e-12))
    assert np.all(np.isfinite(out))
    assert np.allclose(out, expected)


@pytest.mark.parametrize(
    "transform,values,expected",
    [
        ("none", [-2.0, 0.0, 3.0], [-2.0, 0.0, 3.0]),
        ("log1p", [-2.0, 0.0, 3.0], [0.0, 0.0, np.log1p(3.0)]),
        ("sqrt", [-2.0, 0.0, 9.0], [0.0, 0.0, 3.0]),
    ],
)
def test_existing_feature_transforms_unchanged(transform, values, expected):
    arr = np.asarray(values, dtype=float)
    out = _feature_transform(arr, transform)
    assert np.allclose(out, np.asarray(expected, dtype=float))


@pytest.mark.parametrize("transform", ["bogus", "log2", "LOG"])
def test_unknown_feature_transform_raises(transform):
    with pytest.raises(FitError):
        _feature_transform(np.array([1.0, 2.0]), transform)


@pytest.mark.parametrize("transform", ["none", "log1p", "sqrt", "log"])
def test_model_spec_accepts_target_transforms(transform):
    spec = ModelSpec(
        family="linear",
        features=["x"],
        target_kind="continuous",
        target_transform=transform,
    )
    assert spec.target_transform == transform
    assert spec.model_dump()["target_transform"] == transform


@pytest.mark.parametrize("transform", ["bogus", "LOG", "log2", "", "ln"])
def test_model_spec_rejects_invalid_target_transforms(transform):
    with pytest.raises(ValidationError):
        ModelSpec(family="linear", features=["x"], target_transform=transform)


def test_model_spec_defaults_and_log_feature_transform_roundtrip():
    default = ModelSpec(family="linear", features=["x"])
    assert default.target_transform == "none"
    spec = ModelSpec(
        family="linear",
        features=["x"],
        target_transform="log",
        feature_transforms={"x": "log"},
    )
    restored = ModelSpec.model_validate(spec.model_dump())
    assert restored.target_transform == "log"
    assert restored.feature_transforms == {"x": "log"}


@pytest.mark.parametrize("transform", ["bogus", "log2", "LOG"])
def test_fit_rejects_unknown_feature_transform(transform):
    frame = pd.DataFrame({"x": np.linspace(1.0, 10.0, 8), "y": np.linspace(2.0, 9.0, 8)})
    spec = ModelSpec(
        family="linear",
        features=["x"],
        target_kind="continuous",
        feature_transforms={"x": transform},
    )
    with pytest.raises(FitError):
        fit_model(spec, frame, "y")


def _positive_log_frame(n=12):
    x = np.linspace(1.0, 12.0, n)
    z = np.linspace(2.0, 5.0, n)
    y = np.exp(0.5 + 0.25 * x)
    return pd.DataFrame({"x": x, "z": z, "y": y})


@pytest.mark.parametrize(
    "spec_kwargs",
    [
        {"features": ["x"]},
        {"features": ["x", "z"]},
        {"features": ["x", "z"], "regularization": 0.25},
        {"features": ["x"], "target_kind": "count"},
        {"features": ["x"], "target_kind": "time_series"},
    ],
)
def test_fit_log_target_models_predict_finite_positive(spec_kwargs):
    frame = _positive_log_frame()
    spec = ModelSpec(
        family="linear",
        target_kind=spec_kwargs.get("target_kind", "continuous"),
        target_transform="log",
        features=spec_kwargs["features"],
        regularization=spec_kwargs.get("regularization"),
    )
    model = fit_model(spec, frame, "y")
    pred = model.predict(frame)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0)
    assert np.all(np.isfinite(model.predict(frame.iloc[:4])))
    assert model.coefficients


@pytest.mark.parametrize(
    "index,value",
    [(0, 0.0), (5, -1.0), (11, 0.0), (3, -1e-9)],
)
def test_fit_log_target_rejects_nonpositive_rows(index, value):
    frame = _positive_log_frame()
    frame.loc[index, "y"] = value
    spec = ModelSpec(
        family="linear",
        features=["x"],
        target_kind="continuous",
        target_transform="log",
    )
    with pytest.raises(FitError):
        fit_model(spec, frame, "y")


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_fit_log_target_drops_nonfinite_target_rows(bad_value):
    frame = _positive_log_frame()
    frame.loc[0, "y"] = bad_value
    spec = ModelSpec(
        family="linear",
        features=["x"],
        target_kind="continuous",
        target_transform="log",
    )
    model = fit_model(spec, frame, "y")
    pred = model.predict(frame)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0)


def test_fit_log_target_recovers_exact_log_linear_coefficients():
    frame = _positive_log_frame()
    spec = ModelSpec(
        family="linear",
        features=["x"],
        target_kind="continuous",
        target_transform="log",
    )
    model = fit_model(spec, frame, "y")
    assert np.allclose(model.coefficients["intercept"], 0.5, atol=1e-8)
    assert np.allclose(model.coefficients["x"], 0.25, atol=1e-8)
    assert np.allclose(model.predict(frame), frame["y"], rtol=1e-6)


def test_fit_log_target_with_sample_weight():
    frame = _positive_log_frame()
    weights = np.linspace(1.0, 2.0, len(frame))
    spec = ModelSpec(
        family="linear",
        features=["x", "z"],
        target_kind="continuous",
        target_transform="log",
    )
    model = fit_model(spec, frame, "y", sample_weight=weights)
    pred = model.predict(frame)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0)


def test_fit_log_feature_transform_clips_nonpositive_and_nan_features():
    x = np.array([-5.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0, 16.0, np.nan, 64.0])
    y = np.exp(0.2 + 0.1 * np.arange(len(x)))
    frame = pd.DataFrame({"x": x, "y": y})
    spec = ModelSpec(
        family="linear",
        features=["x"],
        target_kind="continuous",
        feature_transforms={"x": "log"},
    )
    model = fit_model(spec, frame, "y")
    assert np.all(np.isfinite(model.predict(frame)))


def test_fit_log_feature_transform_median_negative_floor():
    x = np.array([-100.0, -50.0, -10.0, np.nan, -20.0, -30.0])
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    frame = pd.DataFrame({"x": x, "y": y})
    spec = ModelSpec(
        family="linear",
        features=["x"],
        target_kind="continuous",
        feature_transforms={"x": "log"},
    )
    model = fit_model(spec, frame, "y")
    assert np.all(np.isfinite(model.predict(frame)))


def test_fit_log_target_and_feature_with_interaction():
    frame = _positive_log_frame()
    spec = ModelSpec(
        family="linear",
        features=["x", "z"],
        interactions=[("x", "z")],
        target_kind="continuous",
        target_transform="log",
        feature_transforms={"x": "log", "z": "sqrt"},
    )
    model = fit_model(spec, frame, "y")
    pred = model.predict(frame)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0)
    assert "x:z" in model.coefficients


@pytest.mark.parametrize(
    "target_transform,feature_transform",
    [
        ("none", "none"),
        ("none", "sqrt"),
        ("sqrt", "none"),
        ("log1p", "log1p"),
        ("sqrt", "sqrt"),
    ],
)
def test_existing_transform_fit_combinations_unchanged(
    target_transform, feature_transform
):
    x = np.linspace(1.0, 10.0, 12)
    z = np.linspace(2.0, 6.0, 12)
    y = 1.0 + 0.5 * x + 0.25 * z
    frame = pd.DataFrame({"x": x, "z": z, "y": y})
    spec = ModelSpec(
        family="linear",
        features=["x", "z"],
        target_kind="continuous",
        target_transform=target_transform,
        feature_transforms={"x": feature_transform, "z": feature_transform},
    )
    model = fit_model(spec, frame, "y")
    pred = model.predict(frame)
    assert pred.shape == (len(frame),)
    assert np.all(np.isfinite(pred))
