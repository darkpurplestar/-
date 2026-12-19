import math
from io import StringIO

import pytest

from src.data import COEFFICIENTS, DATA, EXPERIMENT_HEADER, read_experiment, read_json
from src.models import MISSING, UNAVAILABLE, predict_bloating, predict_gas, response_grid


def test_defaults_do_not_invent_values():
    assert read_experiment().empty
    for s, summary in read_json(DATA / "longitudinal_summary.json")["subjects"].items():
        coeffs = read_json(COEFFICIENTS)[s]
        assert predict_gas(0, 0, summary, coeffs) == UNAVAILABLE
        assert predict_bloating(s, 0, 0, 0, summary, coeffs) == MISSING
        assert response_grid(s, 1, summary, coeffs) is None


def test_experiment_template():
    assert EXPERIMENT_HEADER == "condition,time_min,gas_ml\n"
    assert (DATA / "biological_experiment.csv").read_text(encoding="utf-8-sig").splitlines()[0] == EXPERIMENT_HEADER.strip()
    frame = read_experiment(StringIO(EXPERIMENT_HEADER))
    assert frame.empty and list(frame) == ["time_min", "water_ml", "glucose_ml", "sorbitol_ml"]
    assert read_experiment(StringIO("time_min,water_ml,glucose_ml,sorbitol_ml\n")).empty


@pytest.mark.parametrize("condition", ["water", "glucose", "sorbitol"])
def test_experiment_requires_confirmed_gas(condition):
    with pytest.raises(ValueError, match="gas_ml"):
        read_experiment(StringIO(EXPERIMENT_HEADER + f"{condition},15,\n"))


def test_formula_identities_only():
    # Mathematical identity checks, never saved as research coefficients.
    summary = {"means": dict(fodmap=0, flatulence=0, stress=0), "poisson": {"irr": math.e}}
    cfg = {"poisson": dict(intercept=0, overeating=0),
           "bloating": {"C": dict(intercept=0, flatulence=0, fodmap=0, stress=0, interaction=1)}}
    assert predict_gas(1, 0, summary, cfg) == pytest.approx(math.e)
    assert predict_bloating("C", 2, 0, 3, summary, cfg) == 6
    assert response_grid("C", 0, summary, cfg).shape == (11, 21)


@pytest.mark.parametrize("x", [float("nan"), float("inf"), -1, 21])
def test_invalid_input(x):
    with pytest.raises(ValueError):
        predict_gas(x, 0, {}, {})
