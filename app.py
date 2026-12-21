"""Run with streamlit run app.py."""

from functools import partial

import streamlit as st

from src import care_ui, followup_ui, prediction, study
from src.care_state import clear
from src.data import DATA, ROOT, read_json
from src.interpretation import DISCLAIMER
from src.ui import heading, panel

st.set_page_config(page_title="장–뇌 연구실", page_icon=":material/monitoring:",
                   layout="wide", initial_sidebar_state="auto")
st.html(ROOT / "src" / "style.css")


def welcome():
    from src.home import render
    render(status_page, validation_page, map_page, overview_page)


def longitudinal_view(render):
    def show():
        data = read_json(DATA / "longitudinal_summary.json")
        if not data.get("subjects") or not all(k in data for k in ("days", "initial_train", "label")):
            st.info("종단자료의 대상자와 분석 기간, 자료 구분을 확인하세요.")
            return
        render(data)
    return show


def overview():
    st.page_link(status_page, label="개인 기록 시작 · 현재 장 건강 상태 평가", icon=":material/arrow_forward:")
    longitudinal_view(partial(study.overview, validation_page=validation_page))()


def validation():
    longitudinal_view(partial(prediction.validation, destinations=[status_page, personal_page, advice_page, map_page]))()


def personal():
    prediction.personal(validation_page=validation_page)
    st.page_link(advice_page, label="입력 조건으로 개인 증상 패턴과 권고 확인", icon=":material/arrow_forward:")


def response():
    prediction.response(validation_page=validation_page)


def status():
    care_ui.status(stats_page, diary_page)


def daily():
    from src.diary import editor
    editor()


def stats():
    care_ui.stats(status_page, advice_page, personal_page)


def advice():
    care_ui.advice(status_page, follow_page)


def tracking():
    followup_ui.tracking(status_page, stats_page, advice_page, map_page)


def make_page(func, title, path, icon):
    return st.Page(func, title=title, icon=f":material/{icon}:", url_path=path, default=path == "home")


home_page = make_page(welcome, "시작하기", "home", "home")
overview_page = make_page(overview, "연구 개요", "overview", "space_dashboard")
status_page = make_page(status, "현재 장 건강 상태 평가", "status", "fact_check")
diary_page = make_page(daily, "개인 일지 입력", "daily-diary", "edit_note")
stats_page = make_page(stats, "개인 통계분석", "statistics", "analytics")
validation_page = make_page(validation, "시간순 예측 검증", "validation", "query_stats")
personal_page = make_page(personal, "개인별 예측", "predictor", "tune")
advice_page = make_page(advice, "개인 증상 패턴과 권고", "advice", "forum")
follow_page = make_page(tracking, "권고 후 추적평가", "followup", "event_note")
map_page = make_page(response, "장–뇌 반응지도", "response-map", "grid_on")

groups = {
    "현재 상태 · 안전성 · 생활습관": [home_page, status_page, diary_page],
    "개인 분석과 예측": [stats_page, validation_page, personal_page],
    "관리 방향과 추적": [advice_page, follow_page, map_page],
    "연구결과 · 통계 상세보기": [
        overview_page,
        make_page(study.biological, "효모 발효 실험", "experiment", "science"),
        make_page(study.population, "집단 참고자료", "population", "groups"),
        make_page(longitudinal_view(study.longitudinal), "개인별 종단분석", "longitudinal", "monitoring"),
        make_page(study.interpretation, "연구 해석과 한계", "interpretation", "menu_book"),
    ],
}
page = st.navigation(groups, position="hidden")
with st.sidebar:
    st.html("""<div class="brand">
    <div class="signal" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></div>
    <div><b>장–뇌 연구실</b><small>GUT–BRAIN LAB</small></div></div>""")
    with st.container(gap="xxsmall"):
        for label, links in groups.items():
            st.html(f'<div class="menu">{label}</div>')
            for link in links:
                st.page_link(link, width="stretch")
    st.button("내 기록 비우기", on_click=clear, icon=":material/delete_outline:", width="stretch",
              help="이 탭의 모든 일지와 문진, 분석 결과, 추적 기록을 지웁니다.")
    st.html('<div class="sideinfo">생명과학 · 의학 융합 탐구<br>연구용 프로토타입　/　진단용 아님</div>')

try:
    page.run()
except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
    st.warning("자료를 표시할 수 없습니다. 입력 파일의 형식과 누락 항목을 확인하세요.")
st.html(f'<div class="foot">{DISCLAIMER}</div>')
