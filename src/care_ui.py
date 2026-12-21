"""Pages for the same session-scoped record, from screening to consultation."""

from dataclasses import replace

import streamlit as st

from .care_state import clear, register, responses, screen_for, show_alert
from .clinical_screening import (ADULT, EMERGENCY, FLAGS, HABITS, MINOR, UNKNOWN, UNREVIEWED, Screen,
                                 bowel_pattern, safety, safety_text, symptom_screen)
from .exports import summary_table
from .followup import analyze
from .personal import AUTO, METHODS, OBSERVED, PAIRS
from .personal_ui import _inputs
from .reanalysis import _full_period, _input, _preview, _save_csv, _validation_results
from .recommendation import MIXED, RULES, axis_explanation, recommend
from .statistics import finite
from .ui import feature_text, fmt, heading, metrics, panel, table, title

TERMS = ("개인평균 중심화는 각 날짜의 값에서 자신의 평균을 빼 평소와의 차이를 보는 방법입니다. "
         "Spearman ρ는 두 값의 순위가 함께 오르거나 반대로 움직이는 정도입니다. "
         "IRR은 다른 조건이 같을 때 한 변수가 1단위 높으면 예상 횟수가 몇 배가 되는지를 뜻합니다.")
FIT = ("수정 R²는 변수 수를 고려한 설명력입니다. AIC는 적합도와 복잡도를 함께 비교하며 같은 자료에서 낮을수록 유리합니다. "
       "상호작용은 스트레스 수준에 따라 방귀와 팽만의 관계가 달라지는 정도입니다.")
ERRORS = ("MAE는 절대오차 평균이고 RMSE는 큰 오차에 더 큰 불이익을 주는 지표입니다. "
          "미래예측 모형은 시간순 RMSE, 동점이면 MAE, 다시 동점이면 단순한 모형 순으로 선택합니다.")
SOURCES = ("[Rome V 증상기준](https://theromefoundation.org/rome-v-criteria/) · "
           "[ACG 증상 및 상담 정보](https://gi.org/topics/irritable-bowel-syndrome/) · "
           "[NHS 복통](https://www.nhs.uk/symptoms/stomach-ache/) · "
           "[NHS 탈수](https://www.nhs.uk/conditions/dehydration/)")


def choose(page, start=None):
    records = st.session_state.get("diaries", {})
    if not records:
        if start:
            st.info("현재 장 건강 상태 평가에서 개인 일별 기록을 먼저 연결하세요.")
            st.page_link(start)
        return None
    keys = list(records)
    active = st.session_state.get("active_profile")
    key = st.selectbox("분석을 완료한 개인 기록", keys, format_func=lambda k: records[k].label,
                       index=keys.index(active) if active in records else 0, key="care_choose_" + page)
    st.session_state["active_profile"] = key
    if page not in ("status", "advice"):
        show_alert(key)
    return records[key]


def _screen_questions(key, answers):
    def select(label, field, choices):
        opts = [UNKNOWN, *choices]
        answers[field] = st.selectbox(label, opts, index=opts.index(answers.get(field, UNKNOWN)),
                                      key=f"care_{key}_{field}")
        return answers[field]

    with panel("criteria", "IBS 관련 증상 문진", "Rome V 증상 항목을 참고한 교육용 선별입니다. 다른 질환을 배제할 수 없습니다."):
        age = select("연령 구분", "age", [ADULT, MINOR])
        answers["rome"] = "문진 미완료"
        if age == UNKNOWN:
            st.caption("연령 구분 후 해당 연령의 증상 문항이 열립니다. 위험신호는 지금도 확인할 수 있습니다.")
            return age
        adult = age == ADULT
        left, right = st.columns(2)
        months = left.number_input("증상이 처음 시작된 후 경과 개월 (1개월 미만은 0)", min_value=0,
                                   value=answers.get("months"), key=f"care_{key}_months")
        answers["months"] = months
        unit = "adult_v" if adult else "child_v"
        symptom = "복통 또는 복부 불편감" if adult else "복통"
        period = "최근 3개월" if adult else "최근 2개월"
        days = right.number_input(f"{period} 월평균 {symptom} 일수", 0., 31.,
                                  value=answers.get(unit), step=.1, key=f"care_{key}_{unit}")
        answers[unit] = days

        def question(field, label, extra=()):
            value = select(label, unit + field, ["예", "아니요", *extra])
            return None if value == UNKNOWN else value == "예"

        intermittent = question("episodes", f"{period} 동안 {symptom}이 끊임없이 이어지지 않고 간헐적으로 반복됐나요?")
        menses = question("menses", "증상이 월경 기간에만 나타났나요?", ["해당 없음"])
        predominant = None if adult else question("main", "복통이 가장 주된 증상인가요?")
        st.caption(f"{period} 동안 {symptom}과 함께 나타난 변화를 확인하세요.")
        related = [question(str(i), label) for i, label in enumerate((
            "배변 전후에 증상이 달라졌나요?", "증상과 함께 배변 횟수가 변했나요?", "증상과 함께 변 형태가 변했나요?"))]
        result = symptom_screen(age, months, days, related, intermittent=intermittent,
                                menses_only=menses, predominant=predominant)
        answers["rome"] = result
        st.write("**문진 참고 결과　" + result + "**")
        st.caption(("성인 · 시작 6개월 이상, 최근 3개월 월평균 3일 이상 반복된 복통 또는 불편감과 관련 항목 2개 이상."
                    if adult else "소아·청소년 · 2개월 이상 월평균 4일 이상 간헐적 복통이 주증상이며 관련 항목 1개 이상.") +
                   " 월경 때만 나타나는 증상은 구분합니다. IBS 진단과 다른 원인의 배제에는 의료진의 평가가 필요합니다.")
        return age


def current_symptoms(key, screen):
    cols = st.columns(2)
    values = {}
    for col, field, label in zip(cols, ("pain", "bloating"), ("현재 복통", "현재 복부팽만")):
        values[field] = col.number_input(label + " (0~10, 선택)", 0., 10., value=getattr(screen, field), step=.5,
                                         key=f"care_{key}_{field}")
    return replace(screen, **values)


def assessment(key):
    answers = responses(key)
    old = screen_for(key)
    age = _screen_questions(key, answers)
    with panel("safety", "02　안전성 / Red Flag", "해당하는 항목을 모두 선택하세요. 문진은 기록별로 구분됩니다."):
        st.caption(EMERGENCY)
        cols = st.columns(2)
        flags = tuple(k for i, (k, label) in enumerate(FLAGS.items())
                      if cols[i % 2].checkbox(label, k in old.flags, key=f"care_{key}_flag_{k}"))
        reviewed = False
        if not flags:
            reviewed = st.checkbox("위 9개 위험신호를 확인했고 현재 해당 사항이 없습니다.",
                                   old.reviewed and not old.flags, key=f"care_{key}_reviewed")
        persistent = st.checkbox("증상이 지속되거나 반복됩니다.", old.persistent,
                                 key=f"care_{key}_persistent")
        st.caption("미확인 상태에서는 자가관리 제안을 보류합니다. 체크한 위험신호가 없어도 질환을 배제할 수 없습니다.")
    with panel("habits", "03　생활습관 및 증상 중증도", "최근에 불편한 항목을 체크하세요. 선택 개수는 생활습관 참고용입니다."):
        current = current_symptoms(key, old)
        levels = [UNKNOWN, "지장 없음", "일부 지장", "일상생활이 어려움"]
        impact = st.radio("증상으로 인한 생활 불편", levels, index=levels.index(old.impact), horizontal=True,
                          key=f"care_{key}_impact")
        cols = st.columns(2)
        habits = tuple(h for i, h in enumerate(HABITS) if cols[i % 2].checkbox(
            h, h in old.habits, key=f"care_{key}_habit_{i}"))
        st.write(f"**관리 필요 요인　{len(habits)} / {len(HABITS)}개**　" + " · ".join(habits))
        st.caption("현재 증상 8점 이상 또는 일상생활이 어려울 때는 보수적으로 의료진 평가를 먼저 안내합니다. 앱 내부의 주의 기준입니다.")
    answers["screen"] = replace(current, flags=flags, reviewed=reviewed, age=age,
                                persistent=persistent, impact=impact, habits=habits, rome=answers["rome"])
    st.caption(SOURCES)


def status(stats_page, diary_page):
    heading("01   /   CHECK-IN", "현재 장 건강 상태 평가",
            "일별 기록에서 평소와 최근 상태를 비교하고, 증상과 위험신호를 확인하세요.", "개인 기록")
    alert = st.container()
    st.page_link(diary_page, label="개인 일지 입력 · 하루 장 건강 기록표")
    with st.expander("개인 일별 기록 연결 · CSV / XLSX", expanded=not st.session_state.get("diaries")):
        st.caption("익명 기록만 사용하세요. 일별 자료와 문진은 이 세션에만 보관하며 새로고침하면 사라집니다.")
        try:
            source = _input(21, manual=True)
            if source:
                if not source[1]:
                    st.info("이전 day 양식은 시간순 예측 검증 → 원자료 재분석에서 확인하세요.")
                elif st.button("이 기록으로 분석", type="primary"):
                    with st.spinner("개인 통계와 두 방식의 시간순 오차를 계산합니다."):
                        saved = analyze(source[0])
                    register(saved)
                    st.session_state.pop("care_choose_status", None)
                    st.success("기록을 연결했습니다. 아래에서 선택된 개인을 확인하세요.")
        except (ValueError, UnicodeError, OSError) as exc:
            st.warning(f"입력 자료 확인 필요 · {exc}")
    record = choose("status")
    key = record.key if record else "guest"
    if record:
        df = record.frame
        bowel = bowel_pattern(df)
        with panel("today", "최근 기록과 개인평균", f"마지막 관찰일 {df.date.iloc[-1]:%Y-%m-%d} · 총 {len(df)}일"):
            last = df.iloc[-1]
            metrics([(label, fmt(last[k], 1), unit) for k, label, unit in (
                ("bloating", "복부팽만", "점"), ("pain", "복통", "점"), ("stress", "스트레스", "점"),
                ("bowel_movement", "배변", "회"), ("fodmap_total", "FODMAP", "점"))])
            table(["항목", "최근 7일 이내 평균", "전체 평균"],
                  [[label, fmt(df[k].tail(7).mean(), 2), fmt(df[k].mean(), 2)] for k, label in (
                      ("bloating", "복부팽만"), ("pain", "복통"), ("flatulence", "방귀 횟수"),
                      ("stress", "스트레스"), ("bowel_movement", "배변 횟수"), ("fodmap_total", "FODMAP"))])
            stool = str(int(last.bristol)) if last.bowel_movement > 0 else "배변 없음"
            st.write(f"**기록 기반 배변 패턴　{bowel['label']}**　·　최근 Bristol {stool}　·　과식한 날 {int(df.overeating.sum())}일")
            st.caption(f"배변한 {bowel['days']}일 중 단단한 변(1~2형) {bowel['hard']}일, 묽은 변(6~7형) {bowel['loose']}일. "
                       "배변일 3일 이상에서 각 형태가 25%를 넘는지 봅니다. 일별 대표값을 이용한 참고 분류입니다.")
        if screen_for("guest") != Screen() and screen_for(key) == Screen():
            st.caption("연결 전 문진이 있습니다. 현재 선택한 사람의 응답일 때만 적용하세요.")
            if st.button("파일 연결 전 작성한 문진을 이 사람에게 적용"):
                responses(key).update(responses("guest"))
                st.session_state.questionnaires.pop("guest")
                for name in list(st.session_state):
                    if name.startswith("care_" + key + "_"):
                        st.session_state.pop(name)
                st.rerun()
    else:
        st.info("파일 없이 먼저 문진할 수 있습니다. 파일 연결 후 같은 사람의 문진인지 확인해 적용하세요.")
    assessment(key)
    if not record:
        axis_panel()
    with alert:
        show_alert(key)
    st.page_link(stats_page, label="다음 · 개인 통계분석", icon=":material/arrow_forward:")
    st.button("세션의 개인 분석 결과 비우기", on_click=clear, key="care_clear")


def _model_guide():
    title("05　Model A/B/C 설명 및 비교", FIT)
    table(["모형", "설명변수"], [["Model " + m, feature_text(m)] for m in "ABC"])


def stats(start, next_page, predictor=None):
    heading("04 — 06   /   ANALYSIS", "개인 통계분석", "선택한 기록의 전체 기간 통계와 시간순 예측오차를 구분해 살펴봅니다.")
    record = choose("stats", start)
    if not record:
        return
    st.caption(TERMS)
    _preview(record.frame)
    _full_period(record.frame, record.report, _model_guide)
    title("06　시간순 미래예측 검증", ERRORS)
    if not record.validations:
        st.info("14일 학습 후 검증하려면 최소 15일이 필요합니다.")
    else:
        tabs = st.tabs(["방귀 실측값 사용", "전체 과정 · 방귀 예측값 사용"])
        for tab, method in zip(tabs, (OBSERVED, AUTO)):
            with tab:
                _validation_results(record.validations[method], 14, len(record.frame), method)
    _save_csv("분석 요약 저장 (CSV)", summary_table(record.report, record.validations), "analysis_summary.csv")
    if predictor and record.profile:
        st.page_link(predictor, label="입력 조건을 바꿔 개인별 예측하기", icon=":material/tune:")
    st.page_link(next_page, label="다음 · 개인 증상 패턴과 권고", icon=":material/arrow_forward:")


def _signed(value, unit):
    return f"{value:+.1f}{unit}" if finite(value) else "계산 불가"


def evidence(result):
    e, s = result["supporting_statistics"], result["current_status"]
    with panel("evidence", "07　개인 증상 패턴", METHODS[e["method"]] + " 기준 · 질환의 원인을 확정하지 않습니다."):
        st.subheader(result["dominant_pattern"])
        for warning in result["uncertainty_warning"]:
            st.warning(warning)
        st.write(f"**모형 선택 신뢰도 참고　{e['stability']}**　·　관찰 {e['days']}일　·　검증 {e['folds']}회")
        gap = f"{e['gap']:.6f}점" if finite(e["gap"]) else "비교 불가"
        st.caption(f"1위와 2위의 RMSE 차이 {gap}. 30일 이상이면 검증 기회가 16회 이상으로 늘어 비교에 도움이 됩니다. "
                   "신뢰도 표시는 자료 길이와 오차 격차에 관한 참고 정보이며 실제 성공 확률을 뜻하지 않습니다.")
        for sentence in result["reasoning"]:
            st.write("• " + sentence)
        title("예측을 뒷받침하는 수치", ERRORS)
        table(["모형", "검증 RMSE", "MAE", "수정 R²", "AIC"],
              [["Model " + m, *[fmt(row[k]) for k in ("rmse", "mae", "adj_r2", "aic")]]
               for m, row in e["models"].items()])
        st.caption(FIT)
        if finite(e["b_gain"]):
            st.write(f"스트레스 추가 후 RMSE 변화 (B 대 A)　{abs(e['b_gain']):.1f}% " +
                     ("감소" if e["b_gain"] > 0 else "증가" if e["b_gain"] < 0 else "동일"))
        st.write(f"방귀×스트레스 계수 {fmt(e['interaction_beta'], 4)}　·　C가 B보다 절대오차가 작은 날 {e['interaction_wins']}일")
        table(["Spearman ρ", "전체", "전반부", "후반부"],
              [[label, fmt(r, 3), *[fmt(x, 3) for x in parts]] for label, r, parts in zip(PAIRS, e["rho"], e["halves"])])
        st.write(f"FODMAP 포아송 IRR　{fmt(e['irr'], 4)}　·　배변 패턴　{s['bowel']['label']}")
        st.caption(TERMS)
        for model, message in e["errors"].items():
            st.caption(f"{model} 검증 제외 · {message}")
        with st.expander("패턴 분류 기준과 한계"):
            st.write(RULES)
            st.write("식이 패턴은 IRR이 1을 넘고 A의 RMSE와 MAE가 최소일 때, 스트레스 패턴은 B가 우세할 때 표시합니다. "
                     "두 경로가 지지되고 두 팽만 상관계수 차이가 0.2 이내면 혼합으로 봅니다. C의 반복 개선은 먼저 평가합니다. "
                     "평소보다 FODMAP 또는 스트레스가 1점 이상 높거나, 방귀가 20% 이상 많거나, 과식한 경우에 기록 우선순위를 조정합니다.")


LIMIT_5HT = ("본 프로그램은 혈중 또는 장점막 세로토닌을 측정하지 않으며, 현재 자료만으로 세로토닌 농도나 수용체 기능을 추정할 수 없습니다. "
             "세로토닌 관련 설명은 장-뇌 축의 생리학적 배경을 이해하기 위한 참고정보입니다.")


def axis_panel(result=None, screen=None, summary=None):
    with panel("gut_brain", "장-뇌 축 설명", "세로토닌(5-HT)과 장의 움직임·감각"):
        st.write("세로토닌은 장과 뇌 모두에서 쓰이는 신호물질로, 몸속 세로토닌 대부분은 소화관에 있습니다. "
                 "장 운동과 분비, 감각 및 내장통증에 관여하며 수용체와 장 상태에 따라 효과가 달라 많을수록 좋은 것은 아닙니다. "
                 "IBS에는 장-뇌 상호작용, 내장과민성, 장운동과 스트레스 등 여러 요소가 함께 작용할 수 있습니다.")
        st.info(LIMIT_5HT)
        if result:
            e, s = result["supporting_statistics"], result["current_status"]
            axis, bowel = e["axis"], s["bowel"]
            st.write("**현재 패턴**　" + ("장-뇌 상호작용 관련 패턴" if axis["linked"] else "개인 기록 요약"))
            st.write(f"Rome V 참고 문진 · {screen.rome}　|　현재 복통 {fmt(screen.pain, 1)} · 팽만 {fmt(screen.bloating, 1)}점")
            st.write(f"하루 평균 배변 {summary['bowel_movements']['mean']:.1f}회 · {bowel['label']} "
                     f"(배변한 {bowel['days']}일 중 Bristol 1~2형 {bowel['hard']}일, 6~7형 {bowel['loose']}일)")
            st.caption("하루 대표 변 형태로 본 경향입니다. 개별 배변을 모두 조사하지 않아 IBS 아형을 판정할 수 없습니다.")
            if bowel["label"] == "설사 우세":
                st.write("장내 세로토닌 신호는 과도한 장운동이나 민감한 장 감각과 관련될 수 있습니다. "
                         "반복되는 설사, 긴박변 또는 복통이 지속되면 의료진과 상담하세요.")
            elif bowel["label"] == "변비 우세":
                st.write("장운동 감소나 일부 세로토닌 신호의 저하가 관련될 수 있다는 연구가 있지만 결과는 일관되지 않습니다. "
                         "변비가 지속되면 의료진과 상담하세요.")
            elif bowel["label"] == "혼합형":
                st.write("단단한 변과 묽은 변이 모두 관찰돼 장운동의 방향을 하나로 설명하기 어렵습니다.")
            st.write(f"입력 조건 · FODMAP {s['food']:.1f}점 · 스트레스 {s['stress']:.1f}점 "
                     f"(개인평균 대비 {s['stress_delta']:+.1f}점) · 과식 {'있음' if s['over'] else '없음'}")
            if screen.habits:
                st.write("생활습관 문진 · " + " · ".join(screen.habits))
            st.write("　".join(f"스트레스–{k} ρ {fmt(v, 3)}" for k, v in axis["rhos"].items()))
            if axis["improves"]:
                best = e["best"]
                st.write(f"시간순 RMSE · Model {best} {fmt(e['models'][best]['rmse'])}점 < Model A {fmt(e['models']['A']['rmse'])}점")
            st.write("**해석**　" + axis_explanation(e))
            if axis["linked"] and not safety_text(screen) and result["dominant_pattern"] == MIXED:
                st.write("**기록할 내용**　식품 제한을 더 늘리기 전에 수면, 스트레스 상황, 활동량을 증상과 함께 기록하세요. "
                         "일상생활에 지장이 계속되면 의료진과 상담하세요.")
            st.caption("탐색 기준 · 21일 이상, 같은 기간 7회 이상 검증, 세 모형의 안정적인 비교와 양의 상관 ρ ≥ 0.60, "
                       "B 또는 C의 A 대비 RMSE 감소를 함께 봅니다. 예측 대상은 복부팽만이며 인과관계나 세로토닌 이상을 판정할 수 없습니다.")
        st.caption("약이나 보충제를 임의로 복용하거나 변경하지 마세요.")
        st.caption("[세로토닌 생리 연구](https://pmc.ncbi.nlm.nih.gov/articles/PMC10373054/) · "
                   "[영국소화기학회 IBS 지침](https://gut.bmj.com/content/early/2021/04/27/gutjnl-2021-324598)")


def advice(start, follow):
    heading("07 — 09   /   PERSONAL GUIDE", "개인 증상 패턴과 권고", "최근 상태를 확인하고, 오늘 어떤 조건을 먼저 기록할지 살펴보세요.")
    banner = st.container()
    record = choose("advice", start)
    if not record:
        return
    key = record.key
    current = current_symptoms(key, screen_for(key))
    responses(key)["screen"] = current
    with banner:
        if safety_text(current):
            if safety(current) == UNREVIEWED:
                st.info(safety_text(current))
            else:
                st.error(safety_text(current))
            st.page_link(start, label="위험신호 및 문진 확인")
        else:
            st.caption("위험신호 없음으로 응답한 기록입니다. 현재 상태가 달라졌다면 문진을 다시 확인하세요.")
            st.page_link(start, label="문진과 위험신호 수정")
    summary = record.report["descriptive"]
    controls = record.profile or dict(id=key, means={k: v["mean"] for k, v in summary.items()},
                                      bounds={k: (v["min"], v["max"]) for k, v in summary.items()})
    mode, food, stress, over, observed = _inputs(controls, "advice")
    if mode == OBSERVED and observed is None:
        st.info("실제 방귀 횟수를 입력하세요.")
        return
    result = recommend(record, current, food, stress, over, observed)
    e, s = result["supporting_statistics"], result["current_status"]
    best = e["best"]
    metrics([("예상 방귀" if mode == AUTO else "실제 방귀", fmt(s["gas"], 2), "회"),
             ("예상 복부팽만", fmt(s["predicted_bloating"], 2), "/ 10"),
             ("개인 최적모형", "Model " + best if best else "보류", ""),
             ("검증 RMSE", fmt(e["models"][best]["rmse"]) if best else "미제공", "")])
    st.caption(f"평균 대비 FODMAP {_signed(s['food_delta'], '점')}　·　스트레스 {_signed(s['stress_delta'], '점')}　·　"
               f"방귀 {_signed(s['gas_pct'], '%')}　·　팽만 표시 범위 0~10점")
    evidence(result)
    axis_panel(result, current, summary)
    with panel("actions", "08　현재 상황별 권고", result["safety_level"]):
        if safety_text(current):
            st.write("상단의 안전 안내가 우선입니다. 생활 조정과 치료 선택지 제안은 보류합니다.")
        else:
            st.write("**1순위**　" + result["primary_recommendation"])
            if result["secondary_recommendation"]:
                st.write("**2순위**　" + result["secondary_recommendation"])
            with st.expander("장-뇌 축 및 장운동 조절을 위한 저위험 자기관리"):
                st.write("• 일정한 시간에 식사하고 과식을 피하며 적절히 수분을 섭취하세요.")
                st.write("• 규칙적으로 자고 적당한 신체활동을 유지하세요.")
                st.write("• 스트레스 상황과 증상을 함께 기록하고 반복해서 증상과 겹치는 음식을 확인하세요.")
                if current.age == ADULT:
                    st.write("• 저포드맵(low-FODMAP) 식사는 필요한 경우 전문가와 상의해 한시적으로 시도하고, "
                             "식품을 다시 도입해 확인하세요. 장기간 일괄 제한하지 마세요.")
                else:
                    st.write("• 식품을 제한하기 전 보호자 및 의료진과 상의하세요.")
        st.caption(result["followup_plan"])
        st.caption("관찰자료 기반 조건부 예측입니다. 행동을 바꿨을 때 나타날 인과효과를 의미하지 않습니다.")
    with panel("consult", "09　치료·의료상담 선택지", "의료진과 상의할 수 있는 선택지입니다. 약물의 선택과 사용은 진료가 필요합니다."):
        if safety_text(current):
            st.write("증상이 시작된 시점과 지속기간, 출혈 여부 및 복용 중인 약을 의료진에게 알려 주세요.")
        else:
            for option in result["medical_consultation_options"]:
                st.write("• " + option)
        st.caption(SOURCES)
    st.page_link(follow, label="다음 · 권고 후 추적평가", icon=":material/arrow_forward:")
