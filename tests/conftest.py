"""Algebraic inputs used solely as test fixtures, never as participant records."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rows():
    i = np.arange(21)
    return pd.DataFrame(dict(date=pd.date_range("2000-01-01", periods=len(i)),
                             fodmap_total=i % 7, flatulence=i % 5, bloating=(i % 11),
                             pain=i % 9, stress=i % 3, overeating=i % 2,
                             bowel_movement=i % 4, bristol=(i % 7) + 1))
