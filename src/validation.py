"""Expanding-window OLS. Two independent evaluations with training-only centering."""

import numpy as np
import pandas as pd

from .data import check_days
from .models import FEATURES, features, fit_poisson
from statsmodels.regression.linear_model import OLS
from .statistics import finite, mae, rmse


def best_model(metrics):
    # Preserve model order to favor simpler models on an exact tie.
    scores = {k: (metrics.get(k) or {}).get("rmse") for k in FEATURES}
    valid = [k for k, v in scores.items() if finite(v) and v >= 0]
    def rank(key):
        error = metrics[key].get("mae")
        return scores[key], error if finite(error) and error >= 0 else float("inf")
    return min(valid, key=rank, default=None)


def _design(model, frame, means):
    x = features(model, frame, means)
    return np.column_stack([np.ones(len(frame)), *x.values()])


def windows(initial_train=14, days=21):
    """Pairs of half-open training slices and their single test index."""
    if not 1 <= initial_train < days:
        raise ValueError("학습 기간을 확인하세요.")
    return [(slice(0, end), end) for end in range(initial_train, days)]


def fold_design(model, train, test):
    """Fit centering on a prefix, applying it unchanged to one held-out row."""
    means = train[["fodmap", "flatulence", "stress"]].mean()
    return _design(model, train, means), _design(model, test, means), means


def _forecast_gas(train, fodmap, overeating):
    # Only known predictors are passed in. Never consult held-out flatulence.
    reference = train.fodmap.mean()
    fit = fit_poisson(train.assign(centered_fodmap=train.fodmap - reference))
    coef = {term: info["beta"] for term, info in fit["coefficients"].items()}
    with np.errstate(over="ignore", under="ignore"):
        gas = np.exp(coef["Intercept"] + coef["centered_fodmap"] * (fodmap - reference)
                     + coef["overeating"] * overeating)
    if not finite(gas) or gas <= 0:
        raise ValueError("예상 방귀 횟수가 유효한 범위를 벗어났습니다.")
    return float(gas), {"poisson_" + k: v for k, v in coef.items()}


def _pipeline_inputs(df, initial_train):
    if "overeating" not in df or df.overeating.isna().any():
        raise ValueError("과식 여부가 없어 1단계를 검증할 수 없습니다.")
    inputs = {}
    for section, end in windows(initial_train, len(df)):
        try:
            inputs[end] = _forecast_gas(df.iloc[section], df.fodmap.iloc[end], df.overeating.iloc[end])
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"Day {end+1}의 1단계 예측 불가 · {exc}") from exc
    return inputs


def _run_folds(df, model, initial_train, gas_inputs):
    rows = []
    for section, end in windows(initial_train, len(df)):
        train = df.iloc[section]
        test = df.iloc[end:end+1][["fodmap", "stress", "day"]].copy()
        if gas_inputs is None:
            gas, stage1 = df.flatulence.iloc[end], {}
        else:
            gas, stage1 = gas_inputs[end]
        test["flatulence"] = gas
        x, nxt, means = fold_design(model, train, test)
        if np.linalg.matrix_rank(x) < x.shape[1]:
            raise ValueError(f"Day {end}까지 변수 간 선형 종속으로 계수를 결정할 수 없습니다.")
        fit = OLS(train.bloating.to_numpy(dtype=float), x).fit()
        predicted = float(fit.predict(nxt)[0])
        actual = float(df.bloating.iloc[end])
        error = actual - predicted
        row = dict(train_end=end, day=end+1, actual=actual, predicted=predicted,
                   prediction_error=error, absolute_error=abs(error), squared_error=error**2,
                   flatulence_input=gas, fodmap_input=test.fodmap.iloc[0],
                   stress_input=test.stress.iloc[0], **stage1)
        if gas_inputs is not None:
            row["overeating_input"] = df.overeating.iloc[end]
        if "date" in df:
            row["date"] = df.date.iloc[end].strftime("%Y-%m-%d")
            row["train_end_date"] = train.date.iloc[-1].strftime("%Y-%m-%d")
        row.update({"train_mean_" + k: v for k, v in means.items()})
        row.update({"beta_" + k: v for k, v in zip(("intercept", *FEATURES[model]), fit.params)})
        rows.append(row)
    folds = pd.DataFrame(rows)
    return {"mae": mae(folds.actual, folds.predicted),
            "rmse": rmse(folds.actual, folds.predicted)}, folds


def walk_forward(frame, model, initial_train=14, days=None, *, pipeline=False):
    if model not in FEATURES:
        raise ValueError("모형을 확인하세요.")
    df = check_days(frame, len(frame) if days is None else days)
    gas = _pipeline_inputs(df, initial_train) if pipeline else None
    return _run_folds(df, model, initial_train, gas)


def evaluate(frame, initial_train=14, days=None, *, pipeline=False):
    df = check_days(frame, len(frame) if days is None else days)
    metrics, details, errors = {}, {}, {}
    if len(df) <= initial_train:
        return {}, {}, {"검증": f"최소 {initial_train + 1}일의 기록이 필요합니다."}
    try:
        # One Poisson refit per day, reused across the three candidate models.
        gas = _pipeline_inputs(df, initial_train) if pipeline else None
    except ValueError as exc:
        return {}, {}, {"Poisson": str(exc)}
    for model in FEATURES:
        try:
            metrics[model], details[model] = _run_folds(df, model, initial_train, gas)
        except (ValueError, np.linalg.LinAlgError, OverflowError) as exc:
            errors[model] = str(exc)
    return metrics, details, errors


def reference_differences(scores, reference):
    rows = []
    for m in FEATURES:
        original = (reference.get(m) or {}).get("rmse")
        current = (scores.get(m) or {}).get("rmse")
        if finite(original) and finite(current):
            rows.append((m, original, current, abs(current - original)))
    return rows
