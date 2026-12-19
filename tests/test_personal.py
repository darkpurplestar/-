"""Conditional predictions, isolated session state and export regression tests."""

from copy import deepcopy
from io import BytesIO
from math import exp

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.models import fit_all
from src.personal import (AUTO, OBSERVED, display_score, forecast, make_profile,
                          outside, profile_summary, surface, validation_for)
from src.report import csv_summary, printable_summary, summary_rows
from src.statistics import correlations, descriptive, person_center
from src.upload import dated_records
from src.validation import best_model, evaluate
from src.visualization import heatmap


@pytest.fixture
def profile(rows):
    frame = dated_records(rows.assign(subject="test-only"))
    report = dict(source="uploaded_personal_record", descriptive=descriptive(frame),
                  spearman=correlations(frame), **fit_all(person_center(frame)))
    validations = {k: evaluate(frame, pipeline=k == AUTO) for k in (AUTO, OBSERVED)}
    return make_profile(frame, report, validations)


def test_poisson_expected_count_and_confidence_interval(profile, rows):
    from statsmodels.formula.api import glm
    from statsmodels.genmod.families import Poisson

    frame = person_center(dated_records(rows))
    fit = glm("flatulence ~ centered_fodmap + overeating", data=frame, family=Poisson()).fit()
    future = pd.DataFrame({"centered_fodmap": [6.25-frame.fodmap.mean()], "overeating": [1]})
    estimate = forecast(profile, 6.25, 2, 1)
    expected = exp(fit.params.Intercept + fit.params.centered_fodmap * (6.25-frame.fodmap.mean())
                   + fit.params.overeating)
    assert estimate["gas"] == pytest.approx(expected)
    np.testing.assert_allclose(estimate["gas_ci"], fit.get_prediction(future).conf_int()[0])
    assert estimate["method"] == AUTO


@pytest.mark.parametrize("model", ["A", "B", "C"])
def test_predictions_match_fitted_ols_and_covariance(model, profile, rows):
    from statsmodels.formula.api import ols

    frame = person_center(dated_records(rows))
    fit = ols(profile["report"]["fit"][model]["formula"], data=frame).fit(
        cov_type="HAC", cov_kwds={"maxlags": 1})
    result = forecast(profile, 3.2, 5.1, 0, observed=8)
    new = pd.DataFrame({"centered_flatulence": [8-frame.flatulence.mean()],
                        "centered_fodmap": [3.2-frame.fodmap.mean()],
                        "centered_stress": [5.1-frame.stress.mean()]})
    pred = result["predictions"][model]
    assert pred["raw"] == pytest.approx(fit.predict(new).iloc[0])
    np.testing.assert_allclose(pred["ci"], fit.get_prediction(new).conf_int()[0])
    assert result["gas"] == 8 and result["gas_ci"] is None
    assert result["method"] == OBSERVED
    assert forecast(profile, 3.2, 5.1, 1, observed=8)["predictions"] == result["predictions"]


def test_selection_and_profile(profile):
    for method in (AUTO, OBSERVED):
        scores, _, _, best = validation_for(profile, method)
        assert best == best_model(scores)
        links, irr, delta = profile_summary(profile, scores)
        assert delta == pytest.approx(scores["B"]["rmse"] - scores["A"]["rmse"])
        assert irr == pytest.approx(exp(profile["coefficients"]["poisson"]["fodmap"]))
        assert len(links) == 3


def test_response_grid_and_extrapolation(profile):
    result = surface(profile, 0, 3.2, 2.5)
    assert result["raw"].shape == (11, 21)
    assert result["score"].min() >= 0 and result["score"].max() <= 10
    assert not outside(profile, 0, 0) and not outside(profile, 6, 2)
    assert outside(profile, 6.1, 2) and outside(profile, 6, 2.1)
    assert result["outside"][10][20] and not result["outside"][1][2]
    assert len(heatmap(result, profile["bounds"], 3.2, 2.5).layout.shapes) >= 2
    assert not np.allclose(result["gas"], surface(profile, 1, 3.2, 2.5)["gas"])
    model = result["model"]
    for f, s in [(0, 0), (10, 4), (20, 10)]:
        assert result["raw"][s, f] == pytest.approx(forecast(profile, f, s, 0)["predictions"][model]["raw"])
        assert result["food_raw"][f] == pytest.approx(forecast(profile, f, 2.5, 0)["predictions"][model]["raw"])
        assert result["stress_raw"][s] == pytest.approx(forecast(profile, 3.2, s, 0)["predictions"][model]["raw"])


@pytest.mark.parametrize("raw,shown", [(-1, 0), (0, 0), (5.75, 5.75), (10.8, 10), (None, None)])
def test_display_clipping_only(raw, shown):
    assert display_score(raw) == shown


def test_missing_coefficients_and_observed_zero(profile):
    unavailable = deepcopy(profile)
    del unavailable["coefficients"]["poisson"]["fodmap"]
    assert forecast(unavailable, 2, 3, 1)["gas"] is None
    assert surface(unavailable, 1, 2, 3) is None
    observed = forecast(unavailable, 2, 3, 0, observed=0)
    assert observed["gas"] == 0
    assert observed["predictions"]["B"]["score"] is not None
    del unavailable["coefficients"]["bloating"]["C"]["interaction"]
    assert forecast(unavailable, 2, 3, 1, 0)["predictions"]["C"]["raw"] is None
    with pytest.raises(ValueError):
        forecast(profile, 1, 1, 1, 0.2)


def test_reports(profile):
    profile["subject"] = "=<em>X</em>"
    result = forecast(profile, 5, 2, 0)
    rows = summary_rows(profile, result, "B")
    html = printable_summary(rows)
    assert "<em>" not in html and "&lt;em&gt;" in html
    csv = pd.read_csv(BytesIO(csv_summary(rows)))
    assert csv.iloc[0, 1].startswith("'=")
    assert dict(rows)["복부팽만 원값"] == result["predictions"]["B"]["raw"]
    assert "Model C RMSE" in html and "95% CI" in html


def test_upload_to_predictor_and_map(rows):
    script = """
import streamlit as st
from src import prediction
page = st.radio("page", ["validation", "personal", "map"])
if page == "validation":
    prediction.uploaded_validation(14, 21)
elif page == "personal":
    prediction.personal()
else:
    prediction.response()
"""
    app = AppTest.from_string(script).run(timeout=45)
    csv = rows.assign(subject="new-person").to_csv(index=False).encode("utf-8-sig")
    app.file_uploader[0].set_value(("unit.csv", csv, "text/csv")).run(timeout=45)
    assert not app.exception
    profile = next(iter(app.session_state["personal_profiles"].values()))
    assert profile["subject"] == "new-person"
    app.radio[0].set_value("personal").run(timeout=45)
    assert not app.exception
    assert len(app.get("plotly_chart")) == 5
    assert len(app.get("download_button")) == 2
    assert app.get("button_group")[1].value == validation_for(profile, AUTO)[-1]
    app.get("button_group")[1].set_value("C").run(timeout=45)
    assert app.get("button_group")[1].value == "C"
    app.get("button_group")[0].set_value(OBSERVED).run(timeout=45)
    assert not app.exception and not app.get("plotly_chart")
    app.number_input[0].set_value(0).run(timeout=45)
    assert not app.exception and len(app.get("plotly_chart")) == 1
    assert app.get("button_group")[1].value == validation_for(profile, OBSERVED)[-1]
    app.radio[0].set_value("map").run(timeout=45)
    assert not app.exception and len(app.get("plotly_chart")) == 4
    app.toggle[0].set_value(True).run(timeout=45)
    assert not app.exception and app.session_state["personal_settings"][profile["id"]]["over"] == 1
    app.button[0].click().run(timeout=45)
    assert not app.exception and not app.get("plotly_chart")


def test_multiple_participants_do_not_share_settings_or_predictions(rows):
    script = """
import streamlit as st
from src import prediction
def upload():
    prediction.uploaded_validation(14, 21, destinations=pages[1:])
    if st.button("next"):
        st.switch_page(pages[1])
def personal():
    prediction.personal(validation_page=pages[0])
def response():
    prediction.response(validation_page=pages[0])
pages = [st.Page(upload), st.Page(personal), st.Page(response)]
st.navigation(pages, position="hidden").run()
"""
    app = AppTest.from_string(script).run(timeout=45)
    people = pd.concat([rows.assign(subject="first"), rows.assign(subject="second", flatulence=rows.flatulence+5)])
    upload = ("test.csv", people.to_csv(index=False).encode(), "text/csv")
    app.file_uploader[0].set_value(upload).run(timeout=45)
    assert not app.exception
    next(w for w in app.selectbox if w.label == "검증할 대상자").select("second").run(timeout=45)
    assert not app.exception
    profiles = app.session_state["personal_profiles"]
    assert {p["subject"] for p in profiles.values()} == {"first", "second"}
    app.button[0].click().run(timeout=45)
    assert not app.exception and len(app.get("plotly_chart")) == 5
    assert profiles[app.session_state["active_profile"]]["subject"] == "second"
    app.slider[0].set_value(17.5).run(timeout=45)
    app.selectbox[0].select_index(0).run(timeout=45)
    assert not app.exception
    assert profiles[app.session_state["active_profile"]]["subject"] == "first"
    assert app.slider[0].value != 17.5


def test_no_personal_forecast_from_reference_or_short_record(rows):
    assert make_profile(rows, {"source": "reference"}, {}) is None
    assert make_profile(rows.iloc[:14], {"source": "uploaded_personal_record"}, {}) is None
