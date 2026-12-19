import numpy as np
import pandas as pd
import pytest

from src.statistics import mae, person_center, rmse


def test_errors():
    assert mae([1, 2], [4, 6]) == 3.5
    assert rmse([1, 2], [4, 6]) == pytest.approx(np.sqrt(12.5))


@pytest.mark.parametrize("a,b", [([], []), ([1], [1, 2]), ([np.nan], [1]), ([1], [np.inf])])
@pytest.mark.parametrize("func", [mae, rmse])
def test_invalid_pairs(func, a, b):
    with pytest.raises(ValueError):
        func(a, b)


def test_centering_is_person_specific():
    x = pd.DataFrame({"subject": ["x", "y", "x", "y"]})
    for k in ("fodmap", "stress", "flatulence"):
        x[k] = [0, 8, 2, 10]
    result = person_center(x)
    for k in ("fodmap", "stress", "flatulence"):
        assert result["centered_" + k].tolist() == [-1, -1, 1, 1]
