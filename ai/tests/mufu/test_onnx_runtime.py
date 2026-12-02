import numpy as np
import pytest

from mufu.onnx_runtime import validate_mc_spread


@pytest.mark.parametrize("defect", ["constant", "one_target", "nan"])
def test_mc_probe_rejects_invalid_draws(defect):
    draws = np.random.default_rng(0).random((50, 3, 2))
    if defect == "constant":
        draws[:] = 1
    elif defect == "one_target":
        draws[:, :, 0] = 1
    else:
        draws[0, 0, 1] = np.nan
    with pytest.raises(ValueError, match="collapsed|nonfinite"):
        validate_mc_spread(draws)
