"""Enter follow-up days, compare with the original baseline and refit on request."""

from dataclasses import replace
from datetime import timedelta

import streamlit as st

from .care_state import register, responses, screen_for
from .care_ui import choose
from .clinical_screening import safety_text
from .followup import Plan, analyze, append_diary, compare
from .personal import METHODS
from .statistics import finite
from .ui import fmt, heading, panel, table, title
from .upload import COLUMNS
from .validation import best_model

LABELS = {"fodmap_total": "FODMAP", "flatulence": "방귀 횟수", "bloating": "복부팽만",
          "pain": "복통", "stress": "스트레스", "overeating": "과식 여부 (0/1)",
          "bowel_movement": "배변 횟수", "bristol": "Bristol (1~7)"}


def _draft(record, state):
    df = record.frame
    first, last = df.date.iloc[0].date(), df.date.iloc[-1].date()
    plan = state.get("plan")
    with panel("plan", "조치와 기간", "조치일을 추적 1일째로 셉니다. 조치일 직전 같은 길이의 기록과 비교합니다."):
        action = st.text_input("선택한 조치 · 개인식별정보 제외", value=plan.action if plan else "",
                               placeholder="예) 식사 시간 기록, 의료진 상담", key="track_action_" + record.key)
        left, right = st.columns(2)
        start = left.date_input("조치일", value=plan.start if plan else last + timedelta(days=1),
                                min_value=first + timedelta(days=1), max_value=last + timedelta(days=1),
                                key="track_date_" + record.key)
        periods = [3, 7, "직접 설정"]
        default = plan.days if plan else 7
        period = right.radio("추적 일수", periods, index=periods.index(default) if default in periods else 2,
                             horizontal=True, key="track_duration_" + record.key)
        if period == "직접 설정":
            period = st.number_input("기간 (일)", 1, 3650, default, key="track_custom_" + record.key)
        if st.button("조치와 기간 저장", key="track_save_" + record.key, type="primary"):
            if not action.strip() or not start:
                st.warning("조치와 날짜를 입력하세요.")
            else:
                state["plan"] = Plan(action.strip(), start, period)
                st.success("현재 세션에 저장했습니다. 기간을 바꿔도 추가한 관찰일은 보존됩니다.")
        if state.get("plan") and (action.strip(), start, period) != (
                state["plan"].action, state["plan"].start, state["plan"].days):
            st.info("아래 비교는 마지막으로 저장한 조치와 기간을 사용합니다.")
    return state.get("plan")


def _entry(frame, state, key, end):
    day = frame.date.max().date() + timedelta(days=1)
    if day > end:
        return
    with st.form("track_entry_" + key + str(day), clear_on_submit=False):
        title(f"{day:%Y-%m-%d}　일별 기록 추가", "이미 입력한 날짜는 덮어쓰지 않습니다. 업로드 양식과 같은 기준으로 기록하세요.")
        fields = {"date": day}
        cols = st.columns(2)
        for i, (name, label) in enumerate(LABELS.items()):
            col = cols[i % 2]
            if name in ("bristol", "overeating"):
                opts = range(1, 8) if name == "bristol" else (0, 1)
                fields[name] = col.selectbox(label, opts, index=None, placeholder="선택")
            elif name in ("flatulence", "bowel_movement"):
                fields[name] = col.number_input(label, min_value=0, value=None, step=1)
            else:
                fields[name] = col.number_input(label, min_value=0., max_value=None if name == "fodmap_total" else 10.,
                                                value=None, step=.1)
        if st.form_submit_button("이 날짜 기록 저장"):
            if any(v is None for v in fields.values()):
                st.warning("빈 항목이 있습니다. 확인된 값만 입력하세요.")
                return
            state["frame"] = append_diary(frame, [fields])
            st.rerun()


def _change(value):
    return f"{value:+.2f}" if finite(value) else "—"


def _compare(summary, plan):
    with panel("changes", "관찰된 변화", f"조치 직전 {summary['before']}일　·　조치 후 {summary['after']} / {plan.days}일"):
        if not summary["after"]:
            st.info("첫 추적일을 기록하면 비교표가 열립니다.")
            return
        rows = []
        for k, r in summary["rows"].items():
            rows.append([LABELS[k], fmt(r["before"], 2), fmt(r["after"], 2), _change(r["change"]),
                         f"{fmt(r['minimum'], 2)} ~ {fmt(r['maximum'], 2)}", _change(r["relative"])])
        table(["변수", "직전 평균", "이후 평균", "차이", "기존 범위", "차이 / 기존 표준편차"], rows)
        st.caption(f"차이 = 이후 − 직전. 기존 범위와 표준편차는 조치 전 전체 {summary['baseline']}일 기준입니다. "
                   "표준편차 1배는 평소 변동 크기 한 단위입니다. 변동이 없거나 자료가 부족하면 —로 표시합니다. "
                   "Bristol은 배변일의 대표값만 비교합니다.")
        if min(summary["before"], summary["after"]) < 7 or not summary["complete"]:
            st.info("기간이 짧거나 기록이 진행 중입니다. 하루의 큰 변화도 평균에 영향을 줄 수 있습니다.")
        st.caption("두 기간의 관찰된 변화입니다. 통계적 유의성이나 조치의 인과효과를 판단할 수 없습니다.")


def _comparison(old, new):
    rows = []
    for method, name in METHODS.items():
        for label, r in (("기존", old), ("갱신", new)):
            scores = r.validations.get(method, ({},))[0]
            best = best_model(scores)
            rows.append([name, label, len(r.frame), "Model " + best if best else "보류",
                         *[fmt(scores.get(m, {}).get("rmse")) for m in "ABC"]])
    table(["방식", "자료", "관찰일", "최적모형", "A RMSE", "B RMSE", "C RMSE"], rows)
    st.caption("갱신한 기록은 검증 기간도 달라집니다. RMSE 차이를 조치 자체의 효과로 해석하지 마세요.")


def tracking(start, stats, advice, response_map):
    heading("10   /   FOLLOW-UP", "권고 후 추적평가", "조치 전후 개인 기록을 비교하고 추가한 관찰값으로 개인모형을 다시 학습합니다.")
    record = choose("track", start)
    if not record:
        return
    if safety_text(screen_for(record.key)):
        st.info("문진을 확인하고 필요한 진료를 우선하세요. 추적표는 상담·관찰 기록에도 사용할 수 있습니다.")
        st.page_link(start)
    st.caption("추적 내용은 이 세션에서만 유지됩니다. 다음 접속에 이어 쓰려면 통합 일지를 저장한 뒤 다시 연결하고 조치와 날짜를 입력하세요.")
    state = st.session_state.setdefault("plans", {}).setdefault(record.key, {})
    plan = _draft(record, state)
    if not plan:
        return
    frame = state.get("frame", record.frame)
    end = plan.start + timedelta(days=plan.days - 1)
    st.text(f"{plan.action}　·　{plan.start} ~ {end}")
    _entry(frame, state, record.key, end)
    summary = compare(frame, plan)
    _compare(summary, plan)
    st.download_button("통합 일지 저장 (익명 CSV)",
                       lambda: frame[list(COLUMNS)].to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8-sig"),
                       "followup_diary.csv", "text/csv", on_click="ignore")
    if len(frame) <= len(record.frame):
        if summary["complete"]:
            st.info("이 구간은 이미 현재 분석에 포함되어 있습니다.")
        return
    st.caption(f"기존 {len(record.frame)}일과 추가 {len(frame)-len(record.frame)}일 전체를 사용합니다. 기존 기록은 그대로 남습니다.")
    if st.button("통합 기록으로 재분석·재학습", type="primary"):
        with st.spinner("개인평균과 회귀계수, 날짜별 예측오차를 다시 계산합니다."):
            updated = analyze(frame)
        register(updated)
        state["updated"] = updated.key
        if not responses(updated.key):
            responses(updated.key).update(responses(record.key))
            responses(updated.key)["screen"] = replace(screen_for(record.key), reviewed=False, pain=None, bloating=None)
    updated = st.session_state.diaries.get(state.get("updated"))
    if updated and len(updated.frame) == len(frame):
        st.success("새 분석 기록을 만들었습니다. 현재 장 건강 상태 평가에서 갱신한 기록의 기간과 위험신호를 다시 확인하세요.")
        st.page_link(start, label="갱신한 기록의 상태 평가")
        _comparison(record, updated)
        for col, page in zip(st.columns(3), (stats, advice, response_map)):
            with col:
                st.page_link(page)
