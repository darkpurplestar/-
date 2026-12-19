"""Session-ready estimates built exclusively from one uploaded person's fitted models."""

from hashlib import sha256
from math import exp, log, sqrt
from statistics import NormalDist

import numpy as np

from .models import FEATURES, features, predict_bloating, predict_gas, response_grid
from .statistics import finite, strength
from .validation import best_model

AUTO = "full_pipeline"
OBSERVED = "symptom_model"
METHODS = {AUTO: "자동 예측", OBSERVED: "실제 방귀 입력"}
TERMS = {"intercept": "Intercept", "fodmap": "centered_fodmap",
         "flatulence": "centered_flatulence", "stress": "centered_stress",
         "interaction": "centered_flatulence:centered_stress", "overeating": "overeating"}
PAIRS = ("FODMAP · 방귀", "방귀 · 복부팽만", "스트레스 · 복부팽만")
Z95 = NormalDist().inv_cdf(.975)


def _betas(fit, keys):
    coefficients = (fit or {}).get("coefficients") or {}
    return {key: (coefficients.get(TERMS[key]) or {}).get("beta") for key in keys}


def record_id(frame):
    return sha256(frame.to_csv(index=False).encode()).hexdigest()[:12]


def make_profile(frame, report, validations):
    """Save no uploaded file, raw diary or fallback coefficients."""
    if report.get("source") != "uploaded_personal_record" or len(frame) <= 14:
        return None
    if "subject" in frame and frame.subject.nunique(dropna=False) != 1:
        raise ValueError("한 사람의 분석 결과만 연결할 수 있습니다.")
    subject = str(frame.subject.iloc[0]) if "subject" in frame else "개인 기록"
    start, end = (x.strftime("%Y-%m-%d") for x in (frame.date.min(), frame.date.max()))
    digest = record_id(frame)
    means = {k: v["mean"] for k, v in report["descriptive"].items()}
    bounds = {k: (v["min"], v["max"]) for k, v in report["descriptive"].items()}
    coefficients = {
        "poisson": _betas(report["poisson"], ("intercept", "fodmap", "overeating")),
        "bloating": {m: _betas(fit, ("intercept", *FEATURES[m])) for m, fit in report["fit"].items()},
    }
    return dict(id=digest, subject=subject, start=start, end=end, days=len(frame), means=means,
                bounds=bounds, report=report, validations=validations, coefficients=coefficients)


def display_score(raw):
    return float(np.clip(raw, 0, 10)) if finite(raw) else None


def outside(profile, food, stress):
    bounds = profile["bounds"]
    return any(not bounds[k][0] <= value <= bounds[k][1]
               for k, value in (("fodmap", food), ("stress", stress)))


def validation_for(profile, method):
    scores, details, errors = profile["validations"].get(method, ({}, {}, {}))
    return scores, details, errors, best_model(scores)


def _mean_interval(fit, values, estimate, log_link=False):
    """Wald interval for a conditional mean, not a new observation."""
    cov = (fit or {}).get("covariance")
    if not cov or not finite(estimate):
        return None
    names = [TERMS[k] for k in values]
    try:
        matrix = np.array([[cov[a][b] for b in names] for a in names], dtype=float)
        x = np.array(list(values.values()), dtype=float)
        variance = float(x @ matrix @ x)
        if not finite(variance) or variance < 0:
            return None
        radius = Z95 * sqrt(variance)
        if log_link:
            return exp(log(estimate) - radius), exp(log(estimate) + radius)
        return estimate - radius, estimate + radius
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def forecast(profile, food, stress, over, observed=None):
    if observed is not None and (not finite(observed) or observed < 0 or observed % 1 != 0):
        raise ValueError("실제 방귀 횟수는 0 이상의 정수입니다.")
    fits = profile["report"]
    coef = profile["coefficients"]
    method = AUTO if observed is None else OBSERVED
    scores, _, _, best = validation_for(profile, method)
    gas_ci = None
    gas = observed
    if method == AUTO:
        gas = predict_gas(food, over, profile, coef)
        if finite(gas):
            gas_ci = _mean_interval(fits["poisson"],
                                    dict(intercept=1, fodmap=food-profile["means"]["fodmap"], overeating=over),
                                    gas, log_link=True)
    predictions = {}
    for m in FEATURES:
        raw = predict_bloating(m, gas, food, stress, profile, coef)
        interval = None
        if finite(raw):
            x = features(m, dict(flatulence=gas, fodmap=food, stress=stress), profile["means"])
            interval = _mean_interval(fits["fit"].get(m), dict(intercept=1, **x), raw)
        predictions[m] = dict(raw=raw if finite(raw) else None, score=display_score(raw), ci=interval)
    return dict(food=food, stress=stress, over=over, method=method, gas=gas if finite(gas) else None,
                gas_ci=gas_ci, scores=scores, best=best, predictions=predictions,
                outside=outside(profile, food, stress))


def surface(profile, over, food, stress):
    """The map and the two input sweeps always use automatic-mode validation."""
    _, _, _, model = validation_for(profile, AUTO)
    if not model:
        return None
    coef = profile["coefficients"]
    raw = response_grid(model, over, profile, coef)
    if raw is None:
        return None
    gas = [predict_gas(f, over, profile, coef) for f in range(21)]
    current = predict_gas(food, over, profile, coef)
    stress_raw = [predict_bloating(model, current, food, s, profile, coef) for s in range(11)]
    food_raw = [predict_bloating(model, g, f, stress, profile, coef) for f, g in enumerate(gas)]
    return dict(model=model, raw=raw, score=np.clip(raw, 0, 10), gas=gas, stress_raw=stress_raw,
                food_raw=food_raw, outside=[[outside(profile, f, s) for f in range(21)] for s in range(11)])


def profile_summary(profile, scores):
    report = profile["report"]
    correlations = report["spearman"]
    links = []
    for name in PAIRS:
        rho = (correlations.get(name) or {}).get("rho")
        links.append((name, rho, strength(rho)))
    irr = ((report["poisson"] or {}).get("coefficients", {}).get("centered_fodmap") or {}).get("irr")
    a, b = [(scores.get(k) or {}).get("rmse") for k in ("A", "B")]
    delta = b - a if finite(a) and finite(b) else None
    return links, irr, delta
