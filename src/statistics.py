"""Small statistical primitives shared by the UI and chronological evaluation."""

import math
from numbers import Real

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PAIRS = {
    "FODMAP · 방귀": ("fodmap", "flatulence"),
    "방귀 · 복부팽만": ("flatulence", "bloating"),
    "스트레스 · 복부팽만": ("stress", "bloating"),
    "FODMAP · 복부팽만": ("fodmap", "bloating"),
    "스트레스 · 복통": ("stress", "pain"),
    "복부팽만 · 복통": ("bloating", "pain"),
    "Bristol · 스트레스": ("bristol", "stress"),
}
VARIABLES = {"fodmap": "FODMAP", "flatulence": "방귀 횟수", "bloating": "복부팽만",
             "pain": "복통", "stress": "스트레스", "bowel_movements": "배변 횟수",
             "bristol": "Bristol", "overeating": "과식 여부 (0/1)"}


def finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def centered(values, reference=None):
    """Without an explicit reference the supplied series defines the person mean."""
    values = np.asarray(values, dtype=float)
    mean = values.mean() if reference is None else reference
    if not finite(mean) or not np.isfinite(values).all():
        raise ValueError("중심화에 필요한 값이 누락되었습니다.")
    return values - mean


def person_center(frame):
    result = frame.copy()
    for name in ("fodmap", "flatulence", "stress"):
        source = "fodmap_total" if name == "fodmap" and "fodmap_total" in frame else name
        series = pd.to_numeric(frame[source], errors="coerce")
        result["centered_" + name] = (series.groupby(frame["subject"]).transform(centered)
                                      if "subject" in frame else centered(series))
    return result


def descriptive(frame):
    stats = frame[list(VARIABLES)].agg(["count", "mean", "std", "median", "min", "max"]).T
    result = stats.rename(columns={"count": "n"}).to_dict("index")
    result["overeating"].update(frequency=int(frame.overeating.sum()),
                                percent=float(frame.overeating.mean() * 100))
    return result


def strength(rho):
    if not finite(rho):
        return "계산 불가"
    for limit, label in [(0.2, "매우 약한"), (0.4, "약한"), (0.6, "중간 정도"), (0.8, "강한")]:
        if abs(rho) < limit:
            return label + " 관계"
    return "매우 강한 관계"


def spearman(left, right):
    pair = pd.DataFrame({"x": left, "y": right}).replace([np.inf, -np.inf], np.nan).dropna()
    n = len(pair)
    if n < 3 or pair.nunique().min() < 2:
        return {"rho": None, "p": None, "n": n}
    result = spearmanr(pair.x, pair.y)
    return {"rho": float(result.statistic), "p": float(result.pvalue), "n": n}


def correlations(frame):
    return {label: spearman(frame[x], frame[y]) for label, (x, y) in PAIRS.items()}


def _errors(actual, predicted):
    a, b = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or not a.size:
        raise ValueError("실측값과 예측값은 길이가 같은 1차원 자료여야 합니다.")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("결측 또는 무한대인 값으로 오차를 계산할 수 없습니다.")
    return a - b


def mae(actual, predicted):
    return float(np.abs(_errors(actual, predicted)).mean())


def rmse(actual, predicted):
    return float(np.sqrt(np.mean(_errors(actual, predicted) ** 2)))
