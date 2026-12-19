"""Purely algebraic test fixtures, never used as study inputs or reference results."""

from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.models import fit_all, model_formula
from src.statistics import correlations, descriptive, mae, person_center, rmse, spearman
from src.upload import COLUMNS, dated_records, default_mapping, map_columns, read_upload, split_subjects
from src.validation import best_model, reference_differences, walk_forward, windows


def file_bytes(frame, ext):
    if ext == "csv":
        return frame.to_csv(index=False).encode("utf-8-sig")
    buf = BytesIO()
    frame.to_excel(buf, index=False, engine="openpyxl")
    return buf.getvalue()


@pytest.mark.parametrize("ext", ["csv", "xlsx"])
def test_preparation(rows, ext):
    renamed = rows.iloc[::-1].rename(columns={"pain": "복통", "date": "my_date"})
    parsed = read_upload(file_bytes(renamed, ext), "test." + ext)
    mapping = default_mapping(parsed)
    mapping["date"] = "my_date"
    frame = dated_records(map_columns(parsed, mapping))
    assert frame.date.is_monotonic_increasing
    assert list(frame.fodmap) == list(rows.fodmap_total)
    assert frame.day.tolist() == list(range(1, 22))
    mapping["pain"] = "stress"
    with pytest.raises(ValueError, match="중복"):
        map_columns(parsed, mapping)


@pytest.mark.parametrize("column", COLUMNS)
def test_missing_value_failure(rows, column):
    rows.loc[0, column] = None
    with pytest.raises(ValueError, match=column):
        dated_records(rows)


def test_noncontiguous_dates(rows):
    with pytest.raises(ValueError, match="중복"):
        dated_records(pd.concat([rows, rows.iloc[:1]]))
    with pytest.raises(ValueError, match="연속"):
        dated_records(rows.drop(index=3))
    rows.loc[20, "date"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="연속"):
        dated_records(rows)


def test_individual_summary_and_center(rows):
    groups = split_subjects(pd.concat([rows.assign(subject="x"), rows.assign(subject="y")]))
    assert set(groups) == {"x", "y"}
    frame = dated_records(groups["x"])
    out = person_center(frame)
    assert "centered_fodmap" not in frame
    assert out.fodmap_total.equals(frame.fodmap_total)
    for term in ("fodmap", "flatulence", "stress"):
        assert out["centered_" + term].mean() == pytest.approx(0)
    stats = descriptive(frame)
    assert stats["overeating"]["mean"] == pytest.approx(10 / 21)
    assert stats["bristol"]["std"] == pytest.approx(rows.bristol.std(ddof=1))
    assert stats["pain"]["n"] == 21
    assert len(correlations(frame)) == 7


def test_spearman_ties_and_invalid_values():
    result = spearman([1, 1, 2, 3, np.nan], [3, 3, 2, 1, 2])
    assert result["rho"] == pytest.approx(-1)
    assert result["p"] == pytest.approx(0)
    assert result["n"] == 4
    assert spearman([1, 1, 1], [1, 2, 3]) == dict(rho=None, p=None, n=3)


def test_formulae():
    base = "bloating ~ centered_flatulence + centered_fodmap"
    assert model_formula("A") == base
    assert model_formula("B") == base + " + centered_stress"
    assert model_formula("C") == model_formula("B") + " + centered_flatulence:centered_stress"


def test_poisson_hac_vif_and_recovery(rows):
    frame = person_center(dated_records(rows))
    result = fit_all(frame)
    assert not result["errors"]
    stage1 = result["poisson"]
    assert stage1["df_resid"] == 18
    assert stage1["dispersion"] == pytest.approx(stage1["pearson_chi2"] / 18)
    assert len(stage1["coefficients"]) == 3
    for info in stage1["coefficients"].values():
        assert info["irr_low"] <= info["irr"] <= info["irr_high"]
        assert info["irr"] == pytest.approx(np.exp(info["beta"]))
    for m, fit in result["fit"].items():
        assert fit["cov_type"] == "HAC" and fit["maxlags"] == 1
        assert len(fit["coefficients"]) == {"A": 3, "B": 4, "C": 5}[m]
        assert all(np.isfinite(fit[k]) for k in ("r2", "adj_r2", "aic", "bic"))
    assert set(result["vif"]["C"]) == {"fodmap", "flatulence", "stress", "interaction"}
    assert min(result["vif"]["B"].values()) >= 1 - 1e-10
    partial = fit_all(frame.assign(overeating=0))
    assert partial["poisson"] is None and len(partial["fit"]) == 3
    singular = fit_all(frame.assign(centered_flatulence=frame.centered_fodmap))
    assert np.isinf(singular["vif"]["A"]["fodmap"])
    assert np.isinf(singular["vif"]["B"]["fodmap"])
    assert not singular["fit"]


def test_windows():
    pairs = windows()
    assert len(pairs) == 7
    for (train, idx), expected in zip(pairs, range(14, 21)):
        assert list(range(21))[train] == list(range(expected))
        assert idx == expected


@pytest.mark.parametrize("model", ["A", "B", "C"])
def test_fold_local_means_and_no_leakage(rows, model):
    frame = dated_records(rows)
    metrics, original = walk_forward(frame, model)
    assert np.allclose(original.prediction_error, original.actual - original.predicted)
    assert metrics["mae"] == pytest.approx(mae(original.actual, original.predicted))
    assert metrics["rmse"] == pytest.approx(rmse(original.actual, original.predicted))
    assert original.date.tolist() == frame.date.dt.strftime("%Y-%m-%d")[14:].tolist()
    for i, row in original.iterrows():
        cutoff = 14 + i
        for name in ("fodmap", "flatulence", "stress"):
            assert row["train_mean_" + name] == pytest.approx(frame[name][:cutoff].mean())
    # A shifted future must not affect either Day 15's prediction or its training means.
    altered = frame.copy()
    altered.loc[15:, ["fodmap", "flatulence", "stress"]] = [20, 23, 10]
    altered.loc[14:, "bloating"] = 10
    _, updated = walk_forward(altered, model)
    assert original.predicted[0] == pytest.approx(updated.predicted[0])
    assert original.train_mean_fodmap[0] == updated.train_mean_fodmap[0]
    # Predictors on Day 15 cannot move that day's means, even when its prediction changes.
    frame.loc[14, "fodmap"] = 20
    _, updated = walk_forward(frame, model)
    assert updated.train_mean_fodmap[0] == original.train_mean_fodmap[0]
    assert updated.train_mean_fodmap[1] != original.train_mean_fodmap[1]


def test_score_selection_and_comparison():
    scores = {"A": {"rmse": 2, "mae": 0.1}, "C": {"rmse": 1, "mae": 0.2}}
    assert best_model(scores) == "C"
    assert reference_differences(scores, {"A": {"rmse": 1.5}, "C": {"rmse": None}}) == [
        ("A", 1.5, 2, 0.5)]


@pytest.mark.parametrize("ext", ["csv", "xlsx"])
def test_reanalysis_ui(rows, ext):
    app = AppTest.from_string(
        "from src.data import read_json, DATA\nfrom src.prediction import validation\n"
        "validation(read_json(DATA / 'longitudinal_summary.json'))"
    ).run(timeout=45)
    assert [tab.label for tab in app.tabs] == ["기존 연구 결과", "원자료 재분석"]
    assert not app.tabs[1].get("plotly_chart")
    mime = "text/csv" if ext == "csv" else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    app.file_uploader[0].set_value(("test." + ext, file_bytes(rows, ext), mime)).run(timeout=45)
    assert not app.exception
    assert app.success[0].value == "분석 가능한 데이터입니다."
    assert {chart.key for chart in app.tabs[1].get("plotly_chart")} == {
        "raw_timeseries", "raw_spearman", "symptom_model_bars", "symptom_model_line",
        "symptom_model_errors", "full_pipeline_bars", "full_pipeline_line", "full_pipeline_errors",
    }
    for i, method in enumerate(["symptom_model", "full_pipeline"]):
        details = app.dataframe[i].value
        assert len(details) == 3 * 7
        assert set(details.validation) == {method}
        assert set(details.model) == {"A", "B", "C"}
    assert "centered_fodmap" in app.dataframe[2].value
    vif_table = next(el.proto.body for el in app.tabs[1].get("html") if "<th>VIF</th>" in el.proto.body)
    for model, count in [("A", 2), ("B", 3), ("C", 4)]:
        assert vif_table.count(f"<td>Model {model}</td>") == count
    for label in ("방귀 횟수", "FODMAP"):
        assert f"<td>Model A</td><td>{label}</td>" in vif_table
    downloads = [btn.label for btn in app.get("download_button")]
    assert downloads.count("날짜별 모형 예측값 저장") == 2
    assert "분석 요약 저장 (CSV)" in downloads
    assert app.selectbox(key="reference_subject").value is None
    app.selectbox(key="reference_subject").select("B").run(timeout=45)
    assert not app.exception
    assert "기존 대상자 B" in str(app.tabs[1].get("html")) or any(
        "기존 대상자 B" in str(el.proto) for el in app.tabs[1].get("html"))
    app.file_uploader[0].clear().run(timeout=45)
    assert not app.tabs[1].get("plotly_chart")


def test_design_uses_the_training_mean_on_both_sides(rows, monkeypatch):
    from src import validation
    frame = dated_records(rows)
    original = validation._design
    seen = []

    def inspect_design(model, subset, means):
        matrix = original(model, subset, means)
        seen.append((subset.day.tolist(), matrix))
        return matrix

    monkeypatch.setattr(validation, "_design", inspect_design)
    walk_forward(frame, "C")
    for j in range(7):
        end = 14 + j
        train, test = seen[j*2:j*2+2]
        assert train[0] == list(range(1, end + 1))
        assert test[0] == [end + 1]
        columns = ["flatulence", "fodmap", "stress"]
        expected = frame[columns].iloc[end] - frame[columns].iloc[:end].mean()
        np.testing.assert_allclose(test[1][0, 1:4], expected)
        assert test[1][0, 4] == pytest.approx(expected.flatulence * expected.stress)


def test_model_a_vif(rows):
    frame = person_center(dated_records(rows))
    r = frame.centered_flatulence.corr(frame.centered_fodmap)
    expected = 1 / (1 - r**2)
    assert fit_all(frame)["vif"]["A"] == pytest.approx({"flatulence": expected, "fodmap": expected})


@pytest.mark.parametrize("model, width", [("A", 3), ("B", 4), ("C", 5)])
def test_vif_matches_auxiliary_regression(rows, model, width):
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from src.models import vif_values
    frame = person_center(dated_records(rows))
    x = np.column_stack([np.ones(len(frame)), frame.centered_flatulence, frame.centered_fodmap,
                         frame.centered_stress, frame.centered_flatulence * frame.centered_stress])
    for i, value in enumerate(vif_values(frame, model).values(), 1):
        assert value == pytest.approx(variance_inflation_factor(x[:, :width], i))


def test_dispersion_flag_does_not_replace_poisson(rows):
    from src.models import fit_poisson
    frame = person_center(dated_records(rows))
    fit = fit_poisson(frame.assign(flatulence=frame.flatulence * 10))
    assert fit["overdispersed"] and fit["dispersion"] > 1.5
    assert fit["formula"] == "flatulence ~ centered_fodmap + overeating"


def test_invalid_workbook():
    with pytest.raises(ValueError, match="XLSX"):
        read_upload(b"invalid", "bad.xlsx")


def test_original_row_diagnostics_and_recommended_limit(rows):
    from src.upload import inspect_records

    frame = rows.astype(object)
    frame.loc[0, "stress"] = None
    frame.loc[1, "flatulence"] = "not a number"
    frame.loc[2, "date"] = frame.loc[3, "date"]
    frame.loc[4, "bloating"] = 11
    frame.loc[5, "fodmap_total"] = 25
    frame.loc[6, "pain"] = -1
    report = inspect_records(frame.iloc[::-1])
    assert not report.ordered
    assert report.counts["missing"] == 1
    assert report.counts["numeric"] == 1
    assert report.counts["duplicate"] == 2
    assert report.counts["bounds"] == 2
    assert report.above_recommended == [7]
    assert {(line, field) for line, field, _, _ in report.issues} == {
        (2, "stress"), (3, "flatulence"), (4, "date"), (5, "date"), (6, "bloating"), (8, "pain")}
    clean = dated_records(rows.assign(fodmap_total=25, bowel_movement=0.5))
    assert clean.fodmap.eq(25).all()


@pytest.mark.parametrize("key,value", [
    ("fodmap_total", -1), ("flatulence", 0.5), ("flatulence", -1),
    ("bloating", 11), ("stress", -1), ("pain", 10.1), ("overeating", 0.2),
    ("bowel_movement", -1), ("bristol", 0), ("bristol", 8),
])
def test_range_diagnostics(rows, key, value):
    from src.upload import inspect_records

    frame = rows.astype(object)
    frame.loc[12, key] = value
    report = inspect_records(frame)
    assert report.counts["bounds"] == 1
    assert report.issues[0][:2] == (14, key)


def test_summary_and_strength_thresholds(rows):
    from src.statistics import strength
    stats = descriptive(dated_records(rows))
    assert stats["stress"]["median"] == rows.stress.median()
    assert stats["overeating"]["frequency"] == rows.overeating.sum()
    assert stats["overeating"]["percent"] == pytest.approx(100 * rows.overeating.mean())
    assert [strength(x) for x in (0.199, -0.2, 0.4, -0.6, 0.8)] == [
        "매우 약한 관계", "약한 관계", "중간 정도 관계", "강한 관계", "매우 강한 관계"]


def test_rmse_mae_ties_and_absolute_difference():
    scores = {"A": {"rmse": 1, "mae": 1}, "B": {"rmse": 1, "mae": 0.5},
              "C": {"rmse": 1.2, "mae": 0.1}}
    assert best_model(scores) == "B"
    assert reference_differences(scores, {"A": {"rmse": 2}}) == [("A", 2, 1, 1)]


def test_pipeline_uses_no_test_gas_or_future_observations(rows, monkeypatch):
    from src import validation

    frame = dated_records(rows)
    training_days = []
    original = validation.fit_poisson

    def record(train):
        training_days.append(train.day.tolist())
        assert train.centered_fodmap.mean() == pytest.approx(0)
        return original(train)

    monkeypatch.setattr(validation, "fit_poisson", record)
    scores, details, errors = validation.evaluate(frame, pipeline=True)
    assert not errors and set(scores) == {"A", "B", "C"}
    assert training_days == [list(range(1, n+1)) for n in range(14, 21)]
    changed = frame.copy()
    changed.loc[14:, ["flatulence", "bloating"]] = [42, 9]
    changed.loc[15:, ["fodmap", "stress", "overeating"]] = [19, 8, 1]
    _, altered = validation.walk_forward(changed, "C", days=21, pipeline=True)
    first = details["C"].iloc[0]
    assert first.predicted == pytest.approx(altered.predicted[0])
    assert first.flatulence_input == pytest.approx(altered.flatulence_input[0])
    assert first.flatulence_input != frame.flatulence.iloc[14]
    x = first.fodmap_input - first.train_mean_fodmap
    y = first.stress_input - first.train_mean_stress
    gas = np.exp(first.poisson_Intercept + first.poisson_centered_fodmap * x +
                 first.poisson_overeating * first.overeating_input)
    assert first.flatulence_input == pytest.approx(gas)
    z = gas - first.train_mean_flatulence
    assert first.predicted == pytest.approx(first.beta_intercept + first.beta_fodmap * x +
        first.beta_stress * y + first.beta_flatulence * z + first.beta_interaction * z * y)
    assert first.absolute_error == pytest.approx(abs(first.actual - first.predicted))
    assert first.squared_error == pytest.approx((first.actual - first.predicted)**2)


def test_pipeline_unavailable_does_not_substitute_observations(rows):
    from src.validation import evaluate
    frame = dated_records(rows.assign(overeating=0))
    assert len(evaluate(frame)[0]) == 3
    scores, details, errors = evaluate(frame, pipeline=True)
    assert not scores and not details and "Poisson" in errors


def test_exports_preserve_mode_and_values(rows):
    from src.validation import evaluate
    from src.exports import prediction_table, summary_table

    frame = dated_records(rows)
    report = dict(descriptive=descriptive(frame), spearman=correlations(frame), **fit_all(person_center(frame)))
    validations = {m: evaluate(frame, pipeline=(m == "full_pipeline"))
                   for m in ("symptom_model", "full_pipeline")}
    summary = summary_table(report, validations)
    assert {"median", "rho", "p_value", "beta", "irr", "adjusted_r2", "aic", "mae", "rmse",
            "selected_model"}.issubset(summary.columns)
    for method, (scores, details, _) in validations.items():
        selected = best_model(scores)
        group = summary.loc[summary.validation == method]
        assert len(group) == 3
        assert set(group.selected_model) == {"Model " + selected}
        wide = prediction_table(scores, details, method)
        restored = pd.read_csv(BytesIO(wide.to_csv(index=False).encode("utf-8-sig")))
        assert len(restored) == 7
        assert restored.columns.tolist()[:6] == [
            "date", "actual", "predicted_Model_A", "predicted_Model_B", "predicted_Model_C",
            "selected_model_prediction"]
        np.testing.assert_allclose(restored.selected_model_prediction, details[selected].predicted)
        assert set(restored.validation) == {method}


@pytest.mark.parametrize("n", [1, 14, 15, 18])
def test_short_record_ui(rows, n):
    app = AppTest.from_string("from src.reanalysis import uploaded_validation\nuploaded_validation(14, 21)").run(timeout=45)
    app.file_uploader[0].set_value(("unit.csv", file_bytes(rows.iloc[:n], "csv"), "text/csv")).run(timeout=45)
    assert not app.exception
    if n <= 14:
        assert any("최소 15일" in msg.value for msg in app.info)
        assert not any("예측값 저장" in btn.label for btn in app.get("download_button"))
    else:
        assert len(app.dataframe[0].value) == (n-14)*3
