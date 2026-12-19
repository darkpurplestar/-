"""Predictor and map views. Only session profiles from completed uploads are eligible."""

import numpy as np
import streamlit as st

from . import visualization as viz
from .care_state import clear, show_alert
from .recommendation import reliability
from .data import DATA, read_json
from .interpretation import (CLIP_NOTE, EXTRAPOLATION_NOTE, PREDICTION_NOTES, WHAT_IF_NOTE,
                             scenario_note)
from .models import FEATURES, MISSING
from .personal import (AUTO, METHODS, OBSERVED, forecast, outside, profile_summary,
                       surface, validation_for)
from .report import csv_summary, formatted, printable_summary, summary_rows
from .statistics import finite
from .ui import fmt, heading, metrics, note, panel, plot, table, title


def _number(x, digits=4):
    return fmt(x, digits) if finite(x) else "N/A"


def _clear():
    clear()


def _choose(page, validation_page):
    profiles = st.session_state.get("personal_profiles", {})
    if not profiles:
        st.info(MISSING)
        st.write("‘시간순 예측 검증 → 원자료 재분석’에서 익명 CSV 또는 XLSX를 먼저 분석하세요. "
                 "기존 A/B 요약값만으로는 예측하지 않습니다.")
        st.caption("21일 이상을 권장합니다. 최소 15일이 필요하며 14일까지는 학습에 사용합니다.")
        if validation_page:
            st.page_link(validation_page, label="시간순 예측 검증으로 이동", icon=":material/upload_file:")
        return None

    keys = list(profiles)
    active = st.session_state.get("active_profile")
    if active in st.session_state.get("diaries", {}) and active not in profiles:
        st.info("선택한 기록은 15일 미만입니다. 현재 장 건강 상태 평가에서 다른 분석 기록을 선택할 수 있습니다.")
        return None
    def label(key):
        item = profiles[key]
        return f"{item['subject']}　·　{item['start']} ~ {item['end']}　·　{item['days']}일　·　{key[:6]}"

    key = st.selectbox("분석을 완료한 개인 기록", keys, format_func=label,
                       index=keys.index(active) if active in keys else 0, key=page + "_record")
    st.session_state["active_profile"] = key
    item = profiles[key]
    show_alert(key)
    if item["days"] <= 14:
        st.info("미래예측 검증을 수행하기 위한 기록이 부족합니다.")
        return None
    if item["days"] < 21:
        st.warning(f"검증이 {item['days'] - 14}회뿐이라 결과가 불안정합니다. 21일 이상 기록을 권장합니다.")
    return item


def _inputs(profile, page):
    prefix = page + "_" + profile["id"]
    controls = st.session_state.setdefault("personal_settings", {}).setdefault(profile["id"], {})
    means = profile["means"]
    default_food = controls.get("food", min(20., round(float(means["fodmap"]), 1)))
    default_stress = controls.get("stress", round(float(means["stress"]), 1))
    with panel(page + "_input", "예측 조건"):
        if page in ("predict", "advice"):
            method = st.segmented_control("방귀 횟수 입력 방식", list(METHODS), format_func=METHODS.get,
                                          default=controls.get("method", AUTO), required=True, key=prefix + "_mode")
            controls["method"] = method
        else:
            method = AUTO
        left, right = st.columns(2)
        food = left.slider("FODMAP 총점", 0., 20., default_food, .1, key=prefix + "_food")
        stress = right.slider("스트레스", 0., 10., default_stress, .1, key=prefix + "_stress")
        over = int(st.toggle("과식 조건 적용", value=bool(controls.get("over", 0)), key=prefix + "_over"))
        controls.update(food=food, stress=stress, over=over)
        observed = None
        if method == OBSERVED:
            observed = st.number_input("실제 방귀 횟수 (회/일)", min_value=0, step=1,
                                       value=controls.get("observed"), placeholder="0 이상 정수", key=prefix + "_observed")
            controls["observed"] = observed
            st.caption("복부팽만 계산에 방귀 실측값을 사용합니다. 이 모드에서 과식 여부는 입력 기록에만 남습니다.")
        else:
            st.caption("FODMAP과 과식 여부로 방귀 횟수를 추정해 복부팽만 모형에 입력합니다. "
                       "Model B와 C는 스트레스도 사용합니다.")
    if outside(profile, food, stress):
        st.warning("현재 FODMAP 또는 스트레스가 관측 범위를 벗어났습니다. 이 결과는 외삽 예측입니다.")
    return method, food, stress, over, observed


def _scores(profile, result, selected):
    value = result["predictions"][selected]
    optimum = result["best"]
    auto = result["method"] == AUTO
    gas = result["gas"]
    scores = result["scores"]
    current = scores.get(selected, {}).get("rmse")
    metrics([("예상 복부팽만", _number(value["score"], 2), "/ 10"),
             ("예상 방귀" if auto else "실제 방귀", _number(gas, 2 if auto else 0), "회/일"),
             ("개인 최적모형", "Model " + optimum if optimum else "N/A", ""),
             ("최적모형 검증 RMSE", _number(scores.get(optimum, {}).get("rmse"), 6), "점")])
    with panel("estimate", f"현재 예측 · Model {selected}　/　{METHODS[result['method']]}",
               f"FODMAP {result['food']:.1f}　·　스트레스 {result['stress']:.1f}　·　과식 {'예' if result['over'] else '아니요'}"
               f"　·　사용 모형 RMSE {_number(current, 6)}"):
        if selected != optimum:
            st.info("직접 선택한 모형으로 점수를 계산했습니다. 개인 최적모형은 시간순 검증 결과로 유지됩니다.")
        if value["score"] != value["raw"]:
            st.warning(CLIP_NOTE)
            st.write(f"Raw prediction　{value['raw']:.6f}　·　Displayed symptom score　{value['score']:.1f}")
        avg = profile["means"]["flatulence"]
        st.write(f"평균 방귀 횟수　**{avg:.2f}회/일**　　평균 대비　**{gas - avg:+.2f}회/일**")
        for name, ci, unit in [("예상 방귀", result["gas_ci"], "회/일"), ("복부팽만", value["ci"], "점")]:
            if ci:
                st.write(f"{name} 조건부 평균의 95% 신뢰구간　**{ci[0]:.3f} ~ {ci[1]:.3f} {unit}**")
        st.caption("소표본에서 불확실성이 큽니다. 구간은 개별 날짜의 증상이 아닌 평균의 근사 신뢰구간입니다. "
                   "복부팽만은 방귀 입력을 고정한 원점수 기준이며 방귀 예측과 모형 선택의 불확실성은 포함하지 않습니다.")


def _comparison(profile, result, selected):
    with panel("model_compare", "같은 조건의 모형별 예측", "시간순 RMSE 우선 · 동점이면 MAE 비교 · 적합도는 보조지표"):
        rows = []
        for m, value in result["predictions"].items():
            fit = profile["report"]["fit"].get(m, {})
            score = result["scores"].get(m, {})
            status = " · ".join(text for ok, text in [(m == selected, "사용 중"), (m == result["best"], "최적")] if ok)
            rows.append([f"Model {m}", _number(value["score"]), _number(value["raw"], 6),
                         _number(score.get("rmse"), 6), _number(fit.get("adj_r2")), _number(fit.get("aic")), status])
        table(["모형", "표시 점수", "회귀 원값", "검증 RMSE", "Adjusted R²", "AIC", "선택"], rows)
        if any(v["raw"] != v["score"] for m, v in result["predictions"].items() if m != selected):
            st.caption(CLIP_NOTE)
        st.caption("N/A는 계수가 없거나 모든 검증일을 예측할 수 없는 경우입니다. 실제 예측에는 관찰기간 전체로 다시 적합한 계수를 사용합니다.")


def _map(profile, food, stress, over):
    scores, _, errors, best = validation_for(profile, AUTO)
    if not best:
        st.info("전체 과정 검증을 완료한 모형이 없어 자동 예측 반응지도를 만들 수 없습니다.")
        for reason in set(errors.values()):
            st.caption(reason)
        return
    try:
        grid = surface(profile, over, food, stress)
    except (OverflowError, ValueError):
        st.warning("격자의 일부 조건에서 계산 범위를 벗어나 지도를 표시할 수 없습니다.")
        return
    if grid is None:
        st.info(MISSING)
        return
    bounds = profile["bounds"]
    low, high = bounds["fodmap"]
    lo, hi = bounds["stress"]
    with panel("response", f"장–뇌 반응지도 · 자동 예측 최적 Model {best}",
               f"전체 과정 RMSE {scores[best]['rmse']:.6f}　·　과식 {'예' if over else '아니요'}　·　주황색 점은 현재 입력"):
        plot(viz.heatmap(grid, bounds, food, stress), "response_heat")
        st.write(f"**실제 관측 범위**　FODMAP {low:g} ~ {high:g}　·　스트레스 {lo:g} ~ {hi:g}")
        st.caption(EXTRAPOLATION_NOTE + " 흐린 셀은 외삽입니다. 범위 안의 모든 조합이 관찰된 것은 아닙니다.")
        st.caption("색상은 조건부 평균의 점 추정치입니다. 관찰기간이 짧으면 모형과 예상 점수가 달라질 수 있습니다.")
        if np.any(grid["score"] != grid["raw"]):
            st.warning(CLIP_NOTE + " 셀과 그래프에 마우스를 올리면 원값을 볼 수 있습니다.")
        if best == "A":
            st.caption("Model A에는 스트레스 항이 없어 같은 FODMAP에서는 세로 방향의 점수가 일정합니다.")
    with panel("what_if", "조건을 바꿔 본 예상값", "점선은 현재 입력, 회색 부분은 해당 축의 관측 범위 밖입니다. 과식 설정은 고정합니다."):
        title("스트레스 조건 비교", f"FODMAP {food:.1f} 고정")
        plot(viz.scenario_line(grid["stress_raw"], "스트레스", stress, bounds["stress"]), "what_stress")
        st.write(scenario_note(grid["stress_raw"]))
        title("FODMAP 조건 비교", f"스트레스 {stress:.1f} 고정")
        for col, key in zip(st.columns(2), ("gas", "food_raw")):
            with col:
                plot(viz.scenario_line(grid[key], "FODMAP", food, bounds["fodmap"], gas=key == "gas"),
                     "what_" + key)
        note(WHAT_IF_NOTE)


def _profile(profile, result):
    scores = result["scores"]
    links, irr, delta = profile_summary(profile, scores)
    with panel("personal_links", "개인 기록 기반 반응 프로파일", "관련성의 크기는 |ρ| 기준입니다. 의학적 분류가 아닙니다."):
        table(["변수 쌍", "Spearman ρ", "관련성"], [[name, _number(rho, 6), label] for name, rho, label in links])
        st.write(f"과식 여부를 고려한 FODMAP 1점당 예상 방귀 횟수 비율(IRR)　**{_number(irr, 6)}**")
        if finite(irr):
            st.caption(f"포아송 모형에서 개인 평균보다 FODMAP이 1점 높을 때 예상 횟수의 변화율은 {(irr-1)*100:+.2f}%입니다.")
        title("스트레스 정보의 예측 기여", METHODS[result["method"]] + " 검증 · ΔRMSE = Model B − Model A")
        if delta is None:
            st.info("두 모형의 검증 RMSE가 모두 있어야 차이를 계산할 수 있습니다.")
        else:
            label = "예측오차 감소" if delta < 0 else "예측오차 증가" if delta > 0 else "예측오차 동일"
            metrics([("Model A", _number(scores["A"]["rmse"], 6), ""),
                     ("Model B", _number(scores["B"]["rmse"], 6), ""),
                     ("ΔRMSE", f"{delta:+.6f}", "")])
            note(f"스트레스 정보 추가 후 {label}")
        best = result["best"]
        if best:
            title(f"날짜별 실측과 예측 · 최적 Model {best}", "학습 기간을 하루씩 늘린 검증 결과 · 오차 = 실측 − 예측")
            folds = profile["validations"][result["method"]][1][best]
            plot(viz.predicted_path(folds, best), "personal_path")


def _population():
    try:
        data = read_json(DATA / "population_summary.json")
        corr, fit = data["correlations"], data["fit"]
        with panel("pop_reference", f"전교생 참고자료 · n = {int(data['n'])}",
                   "집단의 단면조사 결과입니다. 개인의 학습·예측·모형 선택에는 사용하지 않습니다."):
            table(["변수 쌍", "ρ", "p"], [[k, fmt(corr[k]["rho"]), fmt(corr[k]["p"])]
                   for k in ("스트레스 · 복부팽만", "방귀빈도 · 복부팽만")])
            st.caption(f"집단 Adjusted R²　Model A {fmt(fit['A']['adj_r2'])} → Model B {fmt(fit['B']['adj_r2'])}"
                       f"　·　개선 p = {fmt(fit['B']['p_change'])}")
    except (OSError, ValueError, KeyError, TypeError):
        st.caption("전교생 참고자료를 확인할 수 없습니다.")


def _summary(profile, result, selected):
    rows = summary_rows(profile, result, selected)
    with panel("report", "개인별 예측 요약 리포트", "현재 입력조건과 선택 모형이 반영됩니다. 인쇄하려면 HTML을 열고 Ctrl+P를 누르세요."):
        left, right = st.columns(2)
        left.download_button("CSV 다운로드", lambda: csv_summary(rows), "personal_summary.csv", "text/csv",
                             on_click="ignore", width="stretch")
        right.download_button("인쇄용 HTML", lambda: printable_summary(rows), "personal_summary.html", "text/html",
                              on_click="ignore", width="stretch")
        with st.expander("전체 요약 보기"):
            table(["항목", "결과"], formatted(rows))


def _render(page, validation_page):
    is_map = page == "map"
    if is_map:
        heading("07   /   GUT–BRAIN RESPONSE MAP", "장–뇌 반응지도",
                "개인별 자동 예측 모형에서 식이와 스트레스 조합에 따른 예상 점수를 비교합니다.", "업로드 자료 기반")
    else:
        heading("06   /   PERSONAL PREDICTOR", "개인별 복부팽만 예측",
                "이 프로그램은 증상의 원인을 진단하는 것이 아니라, 반복 기록에서 어떤 정보가 개인의 미래 복부팽만 예측에 유용했는지를 분석합니다.",
                "업로드 자료 기반")
        st.caption("같은 FODMAP 노출과 가스 반응을 보이더라도 복부팽만과 스트레스의 관계는 개인마다 다르게 나타날 수 있습니다.")
    profile = _choose(page, validation_page)
    if not profile:
        return
    method, food, stress, over, observed = _inputs(profile, page)
    if is_map:
        _map(profile, food, stress, over)
        return
    if method == OBSERVED and observed is None:
        st.info("방귀 실측값을 입력하면 실측 방식으로 검증한 모형을 비교합니다.")
        return
    result = forecast(profile, food, stress, over, observed)
    quality = reliability(result["scores"], profile["validations"][method][1], profile["days"])
    for message in quality["warnings"]:
        st.warning(message)
    best = result["best"]
    options = [m for m, pred in result["predictions"].items() if pred["score"] is not None]
    if not options:
        st.info(MISSING)
        st.write("계수를 추정할 수 없습니다. 과식 여부나 다른 변수의 변동이 부족한지 검증 화면에서 확인하세요.")
        if method == AUTO:
            st.caption("실제 방귀 횟수가 있으면 ‘실제 방귀 입력’ 모드에서 복부팽만 모형을 확인할 수 있습니다.")
        return
    if not best:
        st.warning("전체 검증일의 RMSE가 없어 최적모형은 미선택 상태입니다. 직접 선택한 모형은 탐색용입니다.")
    selected = st.segmented_control("예측에 사용할 모형", options, format_func=lambda x: "Model " + x,
                                    default=best if best in options else None, required=best in options,
                                    key="use_" + profile["id"] + method)
    if selected:
        _scores(profile, result, selected)
    _comparison(profile, result, selected)
    if method == AUTO:
        _map(profile, food, stress, over)
    else:
        st.caption("반응지도와 조건 비교는 방귀까지 예측하는 자동 모드에서 제공합니다.")
    _profile(profile, result)
    if selected:
        _summary(profile, result, selected)
    _population()


def prediction_page(page, validation_page):
    try:
        _render(page, validation_page)
    finally:
        if st.session_state.get("personal_profiles"):
            st.caption("현재 세션에만 분석 결과를 보관합니다. 새로고침하거나 아래 버튼으로 목록을 비울 수 있습니다.")
            st.button("세션의 개인 분석 결과 비우기", on_click=_clear, key=page + "_clear")
        for line in PREDICTION_NOTES:
            st.caption(line)
