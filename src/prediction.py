"""Views for chronological model comparison and conditional predictions."""

import streamlit as st

from .personal_ui import prediction_page
from .interpretation import PREDICTION_NOTES
from .statistics import finite
from .reanalysis import uploaded_validation
from .ui import (error_table, feature_text, heading, note, panel,
                 pick, plot, table)
from .visualization import errors_chart


def validation(data, destinations=None):
    subjects = data["subjects"]
    start, days = data["initial_train"], data["days"]
    heading("05   /   PREDICTIVE VALIDATION", "시간순 예측 검증",
            f"첫 {start}일로 시작해 학습 기간을 하루씩 늘리며 다음 날의 복부팽만을 예측합니다. 개인별 RMSE가 가장 작은 모형을 선택합니다.",
            "Walk-forward validation")
    with panel("guide", "복부팽만 후보모형", "대상자 A·B는 사람을, Model A·B·C는 같은 사람에게 적용할 예측식을 나타냅니다."):
        table(["모형", "예측변수", "비교 목적"], [
            ["Model A", feature_text("A"), "식이·가스 중심 모형"],
            ["Model B", feature_text("B"), "스트레스의 추가 정보 평가"],
            ["Model C", feature_text("C"), "스트레스 수준에 따른 방귀와 팽만의 관계 비교"],
        ])
    saved, raw = st.tabs(["기존 연구 결과", "원자료 재분석"])
    with saved:
        st.caption("저장된 A/B 요약값 · " + data["label"])
        _stored_validation(subjects, start, days)
    with raw:
        uploaded_validation(start, days, subjects, destinations)
    for line in PREDICTION_NOTES:
        st.caption(line)


def _stored_validation(subjects, start, days):
    group = {"대상자 " + k: v.get("validation") or {} for k, v in subjects.items()}
    for col, s in zip(st.columns(len(subjects)), subjects):
        with col:
            pick(s, group["대상자 " + s])
    with panel("rmse", "복부팽만 예측오차 비교", f"Walk-forward validation　·　Day {start+1}–{days}　·　개인별 {days-start}회 검증　·　낮을수록 좋음"):
        plot(errors_chart(group), "validation")
        st.caption("Model A　방귀 횟수 + FODMAP　　 Model B　방귀 횟수 + FODMAP + 스트레스")
    note("제공된 요약값에서 스트레스는 대상자 B의 미래 예측에 추가적인 정보를 제공했습니다. "
         "대상자 A에서는 스트레스를 추가해도 예측오차가 줄지 않았습니다.")
    with panel("scores", "모형별 오차 지표", "MAE는 절대오차의 평균입니다. RMSE는 큰 오차에 더 큰 가중치를 둡니다. 단위는 모두 복부팽만 점수입니다."):
        error_table(group)
        if all(not finite((scores.get("C") or {}).get("rmse")) for scores in group.values()):
            st.caption("Model C의 시간순 검증값은 아직 제공되지 않아 현재 선택에서 제외했습니다.")
        st.caption("Adjusted R²와 AIC는 선택 기준에 포함하지 않습니다.")
    with st.expander("검증 절차와 입력 시점 확인"):
        table(["회차", "학습 기간", "예측일"], [[i-start, f"Day 1–{i-1}", f"Day {i}"] for i in range(start+1, days+1)])
        st.write("위 결과는 제공된 요약값입니다. 일별 원자료가 없어 기존 분석의 세부 입력 시점과 날짜별 오차는 확인할 수 없습니다.")
        st.write("원자료 재분석 탭에서는 과거 날짜로만 평균과 선형회귀 계수를 구합니다. 예측일의 FODMAP과 방귀 횟수, "
                 "모형에 따라 스트레스까지 안다고 가정하는 조건부 예측입니다. 예측일의 복부팽만은 오차 계산에만 사용합니다.")


def personal(data=None, validation_page=None):
    prediction_page("predict", validation_page)


def response(data=None, validation_page=None):
    prediction_page("map", validation_page)
