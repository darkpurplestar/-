"""Algebraic unit-test inputs only. No study records are reconstructed."""

import numpy as np
import pandas as pd
import pytest

from src.data import DATA, read_json
from src.validation import best_model, evaluate, walk_forward


@pytest.fixture
def matrix():
    d = np.arange(1, 22)
    return pd.DataFrame(dict(subject="unit", day=d, fodmap=d % 7, flatulence=d % 5,
                             stress=d % 3, bloating=(d % 5) * (d % 3)))


def test_reference_selection():
    ref = read_json(DATA / "longitudinal_summary.json")
    for subject, expected in [("A", "A"), ("B", "B")]:
        scores = ref["subjects"][subject]["validation"]
        assert scores["C"]["rmse"] is None
        assert best_model(scores) == expected
    assert best_model({"A": {"rmse": np.nan}, "B": {"rmse": -1}}) is None
    assert best_model({"A": {"rmse": 0}, "B": {"rmse": 0}}) == "A"


def test_chronology_and_interaction(matrix):
    scores, folds, errors = evaluate(matrix.iloc[::-1])
    assert not errors
    assert best_model(scores) == "C"
    assert scores["C"]["rmse"] < 1e-10
    for model in ("A", "B", "C"):
        assert folds[model].train_end.tolist() == list(range(14, 21))
        assert folds[model].day.tolist() == list(range(15, 22))


def test_held_out_outcomes_never_enter_fit(matrix):
    _, before = walk_forward(matrix, "B")
    matrix.loc[matrix.day >= 16, "bloating"] = 10
    _, after = walk_forward(matrix, "B")
    assert before.predicted[:2].equals(after.predicted[:2])
    assert not before.predicted[2:].equals(after.predicted[2:])


@pytest.mark.parametrize("column,value", [("day", 2), ("subject", "other"), ("flatulence", 1.5),
                                          ("stress", 11), ("fodmap", np.inf), ("bloating", np.nan)])
def test_bad_records(matrix, column, value):
    matrix[column] = matrix[column].astype(object)
    matrix.loc[0, column] = value
    with pytest.raises(ValueError):
        walk_forward(matrix, "A")


def test_singular_folds_not_ranked(matrix):
    matrix["stress"] = 0
    scores, _, errors = evaluate(matrix)
    assert list(scores) == ["A"]
    assert set(errors) == {"B", "C"}


def test_csv_upload_and_incomplete_input(matrix):
    from streamlit.testing.v1 import AppTest

    script = "from src.prediction import uploaded_validation\nuploaded_validation(14, 21)"
    app = AppTest.from_string(script).run(timeout=45)
    bad = matrix.drop(columns="day").to_csv(index=False).encode()
    app.file_uploader[0].set_value(("missing.csv", bad, "text/csv")).run()
    assert not app.exception and "day" in app.warning[0].value
    matrix["bristol"] = None
    valid = matrix.to_csv(index=False).encode("utf-8-sig")
    app.file_uploader[0].set_value(("unit.csv", valid, "text/csv")).run(timeout=45)
    assert not app.exception and not app.warning
    assert len(app.dataframe[0].value) == 21
    assert set(app.dataframe[0].value["model"]) == {"A", "B", "C"}
