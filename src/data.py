"""Local research inputs. Uploads are read from memory only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
COEFFICIENTS = ROOT / "config" / "model_coefficients.json"
EXPERIMENT = {"water_ml": "물", "glucose_ml": "포도당", "sorbitol_ml": "소르비톨"}
EXPERIMENT_HEADER = "condition,time_min,gas_ml\n"
RANGES = {
    "day": (1, None), "fodmap": (0, None), "flatulence": (0, None),
    "stress": (0, 10), "bloating": (0, 10), "pain": (0, 10),
    "overeating": (0, 1), "bowel_movements": (0, None), "bristol": (1, 7),
}
REQUIRED = ("day", "fodmap", "flatulence", "stress", "bloating")


def read_json(path):
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict):
        raise ValueError("JSON 최상위 항목은 객체여야 합니다.")
    return obj


def numeric(series, name, low, high=None, integer=False):
    values = pd.to_numeric(series, errors="coerce")
    if values.isna().any() or not np.isfinite(values).all():
        raise ValueError(f"{name} 열의 결측값 또는 숫자가 아닌 값을 확인하세요.")
    if (values < low).any() or (high is not None and (values > high).any()):
        raise ValueError(f"{name} 열의 허용 범위를 확인하세요 ({low} 이상" +
                         (f", {high} 이하)." if high is not None else ")."))
    if integer and (values % 1 != 0).any():
        raise ValueError(f"{name} 열에는 정수를 입력하세요.")
    return values


def check_days(frame, days=21):
    missing = set(REQUIRED).difference(frame.columns)
    if missing:
        raise ValueError("필수 열 누락 · " + ", ".join(sorted(missing)))
    if "subject" in frame and (frame.subject.isna().any() or frame.subject.nunique() != 1):
        raise ValueError("한 명의 기록만 검증할 수 있습니다.")
    result = frame.copy()
    for name, (low, high) in RANGES.items():
        if name not in frame:
            continue
        mask = frame[name].notna() if name not in REQUIRED else pd.Series(True, index=frame.index)
        vals = numeric(frame.loc[mask, name], name, low, high,
                       name in {"day", "flatulence", "overeating", "bristol"})
        result[name] = vals.reindex(result.index)
    result = result.sort_values("day").reset_index(drop=True)
    if result.day.tolist() != list(range(1, days + 1)):
        raise ValueError(f"Day 1~{days}를 하루에 한 행씩 빠짐없이 입력하세요.")
    return result


def read_records(source):
    frame = pd.read_csv(source, encoding="utf-8-sig", dtype={"subject": "string"})
    if frame.empty or "subject" not in frame:
        raise ValueError("subject 열과 개인별 일별 기록이 필요합니다.")
    frame["subject"] = frame.subject.str.strip()
    if frame.subject.isna().any() or (frame.subject == "").any():
        raise ValueError("subject 열에 익명 대상자 기호를 입력하세요.")
    return frame


def read_experiment(path=DATA / "biological_experiment.csv"):
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if "condition" in frame or "gas_ml" in frame:
        if not {"condition", "time_min", "gas_ml"}.issubset(frame):
            raise ValueError("실험 파일에 condition, time_min, gas_ml 열이 필요합니다.")
        conditions = {key.removesuffix("_ml"): key for key in EXPERIMENT}
        frame["condition"] = frame.condition.astype("string").str.strip().str.lower().map(conditions)
        if frame.condition.isna().any():
            raise ValueError("condition은 water, glucose, sorbitol 중 하나여야 합니다.")
        for col in ("time_min", "gas_ml"):
            frame[col] = numeric(frame[col], col, 0)
        if frame.duplicated(["condition", "time_min"]).any():
            raise ValueError("같은 조건에서 실험 시점이 중복되었습니다.")
        # Preserve the chart's original columns. Unmeasured cells stay missing.
        wide = frame.pivot(index="time_min", columns="condition", values="gas_ml")
        return wide.reindex(columns=list(EXPERIMENT)).rename_axis(columns=None).sort_index().reset_index()

    # Older downloads store one column per condition.
    for col in ("time_min", *EXPERIMENT):
        if col not in frame:
            raise ValueError(f"실험 파일에 {col} 열이 없습니다.")
        frame[col] = numeric(frame[col], col, 0)
    if frame.time_min.duplicated().any():
        raise ValueError("실험 시점이 중복되었습니다.")
    return frame.sort_values("time_min")
