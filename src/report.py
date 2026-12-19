"""A printable and machine-readable summary of a single conditional prediction."""

from html import escape

import pandas as pd

from .interpretation import CLIP_NOTE, PREDICTION_NOTES
from .models import FEATURES
from .personal import METHODS, profile_summary
from .statistics import finite


def summary_rows(profile, result, selected):
    links, irr, delta = profile_summary(profile, result["scores"])
    pred = result["predictions"][selected]
    means = profile["means"]
    rows = [
        ("분석 기록", profile["subject"]), ("관찰 시작", profile["start"]), ("관찰 종료", profile["end"]),
        ("관찰일수", profile["days"]), ("평균 FODMAP", means["fodmap"]),
        ("평균 방귀 횟수", means["flatulence"]), ("평균 스트레스", means["stress"]),
        ("평균 복부팽만", means["bloating"]),
        *[(label + " ρ", rho) for label, rho, _ in links],
        ("포아송 FODMAP IRR", irr), ("검증 방식", METHODS[result["method"]]),
        *[(f"Model {m} RMSE", result["scores"].get(m, {}).get("rmse")) for m in FEATURES],
        ("ΔRMSE (B − A)", delta), ("검증 최적모형", "Model " + result["best"] if result["best"] else None),
        ("사용 모형", "Model " + selected), ("입력 FODMAP", result["food"]),
        ("입력 스트레스", result["stress"]), ("과식 여부", result["over"]),
        ("방귀 입력 방식", "실측" if result["method"] == "symptom_model" else "포아송 추정"),
        ("방귀 횟수", result["gas"]), ("복부팽만 원값", pred["raw"]), ("표시 점수 / 10", pred["score"]),
        ("식이·스트레스 외삽", "예" if result["outside"] else "아니요"),
    ]
    for title, ci in [("예상 방귀", result["gas_ci"]), ("복부팽만", pred["ci"])]:
        if ci:
            rows.extend([(title + " 평균 95% CI 하한", ci[0]), (title + " 평균 95% CI 상한", ci[1])])
    if pred["score"] != pred["raw"]:
        rows.append(("척도 안내", CLIP_NOTE))
    return rows


def formatted(rows):
    return [(name, "N/A" if v is None else f"{v:.6f}" if finite(v) and not isinstance(v, int)
             else str(v)) for name, v in rows]


def csv_summary(rows):
    # Neutralize spreadsheet formulas in a participant-provided identifier.
    def cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return "N/A" if value is None else value

    return pd.DataFrame([(k, cell(v)) for k, v in rows], columns=["항목", "값"]).to_csv(
        index=False).encode("utf-8-sig")


def printable_summary(rows):
    body = "".join(f"<tr><th>{escape(k)}</th><td>{escape(v)}</td></tr>" for k, v in formatted(rows))
    notes = "".join(f"<p>{escape(note)}</p>" for note in PREDICTION_NOTES)
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<title>개인별 예측 요약</title><style>
@page{{size:A4;margin:14mm}}body{{max-width:760px;margin:auto;font:13px/1.45 'Malgun Gothic',sans-serif;color:#162d43}}
h1{{color:#08796f;font-size:21px}}table{{width:100%;border-collapse:collapse}}
th,td{{padding:3px 9px;border-bottom:1px solid #e0e7ee;text-align:left;overflow-wrap:anywhere}}
th{{width:44%;background:#f3f7fa}}p{{font-size:11px;color:#455e73}}tr{{break-inside:avoid}}
</style><body><h1>장–뇌 연구실　/　개인별 예측 요약</h1><table>{body}</table>
<p>신뢰구간은 주어진 입력에서의 평균에 대한 근사 구간입니다. 개별 날짜의 예측구간은 아닙니다.
복부팽만 구간은 방귀 입력을 고정하며 모형 선택과 1단계의 불확실성을 포함하지 않습니다. 단기 기록은 결과가 불안정할 수 있습니다.</p>
{notes}</body></html>"""
