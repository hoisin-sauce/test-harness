import numpy as np, pandas as pd
from whack26.model_search.fit import fit_model, apply_target_transform, inverse_target_transform
from whack26.model_search.types import ModelSpec
def test_log_transform_smoke():
    x=np.array([1.,2.,4.,8.,16.,32.,64.,128.,256.,512.]); y=2*x+1
    frame=pd.DataFrame({"x":x,"y":y})
    t=apply_target_transform(y,"log")
    assert np.allclose(inverse_target_transform(t,"log"), y)
    m=fit_model(ModelSpec(family="linear",features=["x"],target_kind="continuous",target_transform="log"),frame,"y")
    assert np.all(np.isfinite(m.predict(frame)))
