"""Configured predictions and separate fits for uploaded individual records."""

from math import exp, log

import numpy as np

from .statistics import centered, finite

FEATURES = {
    "A": ("flatulence", "fodmap"),
    "B": ("flatulence", "fodmap", "stress"),
    "C": ("flatulence", "fodmap", "stress", "interaction"),
}
LABELS = {"fodmap": "FODMAP", "flatulence": "방귀 횟수", "stress": "스트레스",
          "interaction": "방귀 × 스트레스", "bloating": "복부팽만", "pain": "복통"}
UNAVAILABLE = "prediction unavailable until coefficients are loaded"
MISSING = "Model coefficients not yet loaded"


def check(name, value, maximum=None):
    if not finite(value) or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"{name} 입력 범위를 확인하세요.")


def predict_gas(fodmap, overeating, summary, coefficients):
    check("FODMAP", fodmap, 20)
    if overeating not in (0, 1):
        raise ValueError("과식 여부는 0 또는 1입니다.")
    mean = (summary.get("means") or {}).get("fodmap")
    irr = (summary.get("poisson") or {}).get("irr")
    p = coefficients.get("poisson") or {}
    slope = p.get("fodmap")
    # Compatibility for callers of the original formula API. Uploaded fits
    # always supply the exact log-scale coefficient, never a rounded IRR.
    if "fodmap" not in p and finite(irr) and irr > 0:
        slope = log(irr)
    if not all(map(finite, (p.get("intercept"), p.get("overeating"), slope, mean))):
        return UNAVAILABLE
    try:
        value = exp(p["intercept"] + slope * (fodmap - mean) + p["overeating"] * overeating)
    except OverflowError:
        value = float("inf")
    if not finite(value) or value <= 0:
        raise ValueError("포아송 계수의 단위와 범위를 확인하세요.")
    return value


def features(model, values, means):
    """Same centering convention for OLS folds and configured predictions."""
    terms = {}
    for key in FEATURES[model]:
        if key == "interaction":
            terms[key] = terms["flatulence"] * terms["stress"]
        else:
            terms[key] = centered(values[key], means[key])
    return terms


def predict_bloating(model, gas, fodmap, stress, summary, coefficients):
    check("FODMAP", fodmap, 20)
    check("스트레스", stress, 10)
    if gas is None or gas == UNAVAILABLE or model not in FEATURES:
        return MISSING
    check("방귀 횟수", gas)
    beta = (coefficients.get("bloating") or {}).get(model) or {}
    means = summary.get("means") or {}
    if not all(finite(beta.get(k)) for k in ("intercept", *FEATURES[model])):
        return MISSING
    if not all(finite(means.get(k)) for k in FEATURES[model] if k != "interaction"):
        return MISSING
    x = features(model, dict(flatulence=gas, fodmap=fodmap, stress=stress), means)
    result = float(beta["intercept"] + sum(beta[key] * x[key] for key in x))
    if not finite(result):
        raise ValueError("복부팽만 모형 계수의 범위를 확인하세요.")
    return result


def response_grid(model, overeating, summary, coefficients):
    gas = [predict_gas(f, overeating, summary, coefficients) for f in range(21)]
    if UNAVAILABLE in gas:
        return None
    rows = [[predict_bloating(model, g, f, s, summary, coefficients)
             for f, g in enumerate(gas)] for s in range(11)]
    if any(MISSING in row for row in rows):
        return None
    return np.asarray(rows, dtype=float)


POISSON_FORMULA = "flatulence ~ centered_fodmap + overeating"
DISPERSION_LIMIT = 1.5
DISPERSION_LOW = 0.5
VIF_LIMIT = 5.0


def model_formula(model):
    terms = ["centered_flatulence:centered_stress" if key == "interaction"
             else "centered_" + key for key in FEATURES[model]]
    return "bloating ~ " + " + ".join(terms)


def _check_design(design):
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("변수가 일정하거나 선형 종속이라 개별 계수를 결정할 수 없습니다.")


def _coefficients(fit, poisson=False):
    result = {}
    intervals = fit.conf_int(alpha=0.05)
    for term, beta in fit.params.items():
        low, high = intervals.loc[term]
        info = dict(beta=float(beta), se=float(fit.bse[term]), p=float(fit.pvalues[term]),
                    ci_low=float(low), ci_high=float(high))
        if poisson:
            info.update(irr=exp(beta), irr_low=exp(low), irr_high=exp(high))
        if not all(finite(value) for value in info.values()):
            raise ValueError("계수 또는 표준오차가 유한하지 않습니다.")
        result[term] = info
    return result


def _covariance(fit):
    """Keep term names to align prediction vectors with the fitted covariance."""
    cov = fit.cov_params()
    if not np.isfinite(cov.to_numpy()).all():
        return None
    return cov.to_dict()


def fit_poisson(frame):
    """Fit one person's full record. Inputs must already be centered."""
    import warnings
    from statsmodels.formula.api import glm
    from statsmodels.genmod.families import Poisson
    from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

    if frame.flatulence.nunique() < 2:
        raise ValueError("방귀 횟수의 변동이 없어 포아송 회귀를 평가할 수 없습니다.")
    model = glm(POISSON_FORMULA, data=frame, family=Poisson(), missing="raise")
    _check_design(model.exog)
    if model.df_resid <= 0:
        raise ValueError("잔차 자유도가 부족합니다.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerfectSeparationWarning)
        try:
            fit = model.fit()
        except PerfectSeparationWarning as exc:
            raise ValueError("완전 예측으로 포아송 계수가 불안정합니다.") from exc
    if not fit.converged or fit.df_resid <= 0:
        raise ValueError("포아송 회귀가 수렴하지 않았거나 잔차 자유도가 부족합니다.")
    dispersion = float(fit.pearson_chi2 / fit.df_resid)
    if not finite(dispersion):
        raise ValueError("분산 통계량을 계산할 수 없습니다.")
    coefficients = _coefficients(fit, True)
    return dict(formula=POISSON_FORMULA, coefficients=coefficients, covariance=_covariance(fit),
                fodmap_change_pct=100 * (coefficients["centered_fodmap"]["irr"] - 1),
                underdispersed=dispersion < DISPERSION_LOW,
                pearson_chi2=float(fit.pearson_chi2), df_resid=int(fit.df_resid),
                dispersion=dispersion, overdispersed=dispersion > DISPERSION_LIMIT)


def fit_ols(frame, model):
    from statsmodels.formula.api import ols

    regression = ols(model_formula(model), data=frame, missing="raise")
    _check_design(regression.exog)
    if regression.exog.shape[0] <= regression.exog.shape[1]:
        raise ValueError("잔차 자유도가 부족합니다.")
    if frame.bloating.nunique() < 2:
        raise ValueError("복부팽만이 일정하여 설명력을 평가할 수 없습니다.")
    fit = regression.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    return dict(formula=model_formula(model), cov_type="HAC", maxlags=1,
                coefficients=_coefficients(fit), covariance=_covariance(fit), r2=float(fit.rsquared),
                adj_r2=float(fit.rsquared_adj), aic=float(fit.aic), bic=float(fit.bic))


def vif_values(frame, model):
    """VIF including an intercept in each auxiliary regression, even for singular fits."""
    cols = {key: frame["centered_" + key].to_numpy(dtype=float)
            for key in FEATURES[model] if key != "interaction"}
    if "interaction" in FEATURES[model]:
        cols["interaction"] = cols["flatulence"] * cols["stress"]
    x = np.column_stack([np.ones(len(frame)), *cols.values()])
    result = {}
    for i, key in enumerate(cols, start=1):
        if not np.ptp(x[:, i]):
            result[key] = None
        else:
            # VIF = TSS / RSS. A least-squares projection also works when
            # the auxiliary predictors are redundant but the target is not.
            target = x[:, i]
            others = np.delete(x, i, axis=1)
            if np.linalg.matrix_rank(x) == np.linalg.matrix_rank(others):
                result[key] = float("inf")
                continue
            weights = np.linalg.lstsq(others, target, rcond=None)[0]
            residual = target - others @ weights
            tss = np.sum((target - target.mean()) ** 2)
            rss = residual @ residual
            result[key] = float(tss / rss) if rss > 0 else float("inf")
    return result


def fit_all(frame):
    """Keep usable analyses when a particular fit is unidentifiable."""
    results = {"poisson": None, "fit": {}, "vif": {}, "errors": {}}
    failures = (ValueError, np.linalg.LinAlgError, OverflowError, FloatingPointError)
    try:
        results["poisson"] = fit_poisson(frame)
    except failures as exc:
        results["errors"]["Poisson"] = str(exc)
    for key in FEATURES:
        try:
            results["fit"][key] = fit_ols(frame, key)
        except failures as exc:
            results["errors"]["Model " + key] = str(exc)
        try:
            results["vif"][key] = vif_values(frame, key)
        except failures as exc:
            results["errors"]["VIF " + key] = str(exc)
    return results
