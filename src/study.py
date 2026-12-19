"""Overview, experiment, population reference and within-person analyses."""

import streamlit as st

from . import visualization as viz
from .data import DATA, EXPERIMENT_HEADER, read_experiment, read_json
from .interpretation import ROLES
from .models import LABELS
from .statistics import finite
from .ui import (corr_section, fit_section, fmt, heading, metrics, note, panel,
                 pick, plot, pvalue, subject_choice, title)


def overview(data, validation_page):
    subjects = data["subjects"]
    days, start = data["days"], data["initial_train"]
    heading("01   /   OVERVIEW", "장–뇌 증상과 복부팽만 예측",
            "평소와 다른 식이·가스·스트레스 패턴이 복부팽만과 어떻게 관련되는지 살펴보고, 개인별로 예측오차가 가장 작은 모형을 찾습니다.",
            data["label"])
    metrics([("종단추적 대상자", len(subjects), "명"), ("개인별 추적 기간", days, "일"),
             ("최초 학습 기간", start, "일"), ("개인별 예측 검증", days - start, "회")])
    group = {"대상자 " + s: entry.get("validation") or {} for s, entry in subjects.items()}
    with st.container(key="overview_split"):
        left, right = st.columns([1.65, 1], gap="medium")
    with left, panel("overview", "개인별 미래 예측오차", f"Day {start+1}–{days}　·　RMSE가 낮을수록 실제 점수에 가깝습니다."):
        plot(viz.errors_chart(group, compact=True), "summary")
    with right:
        for s, entry in subjects.items():
            pick(s, entry.get("validation") or {})
        if st.button("검증 결과 보기", icon=":material/arrow_forward:", type="primary", width="stretch"):
            st.switch_page(validation_page)
    note("스트레스를 추가하자 대상자 A의 예측오차는 커졌고 B의 예측오차는 줄었습니다. "
         "현재 비교에는 검증값이 제공된 Model A와 B만 포함했습니다.")
    with panel("flow", "연구 흐름"):
        steps = ["효모 발효 실험", "전교생 장건강 조사", "2인 21일 종단추적", "개인별 예측모형 비교", "최저 RMSE 모형 선택"]
        st.html('<div class="flow">' + '<i>→</i>'.join(
            f'<span><b>0{i}</b>{name}</span>' for i, name in enumerate(steps, 1)) + '</div>')
        st.caption("실험과 단면조사는 별도의 참고자료입니다. 개인 예측에는 해당 개인의 종단자료만 사용합니다.")
    st.caption("관찰자료 기반 결과이며 인과관계를 의미하지 않습니다. 종단분석에는 개발용 모의 자료의 요약값을 사용했습니다.")


def biological():
    heading("02   /   BIOLOGICAL EXPERIMENT", "효모 발효 실험", ROLES[0][2], "보조 생물학 실험")
    with panel("gas", "시간별 기체 발생량", "물 · 포도당 · 소르비톨 조건에서 측정한 기체량을 비교합니다."):
        frame = read_experiment()
        if frame.empty:
            st.info("최종 측정값 대기 중입니다. 자료가 확정되면 세 조건의 시간별 그래프가 여기에 표시됩니다.")
        else:
            plot(viz.experiment(frame), "experiment")
            st.dataframe(frame, hide_index=True)
        st.caption("data/biological_experiment.csv에 condition(water, glucose, sorbitol 중 하나), "
                   "time_min(분), gas_ml(mL) 순서로 조건과 시점마다 한 행씩 기록하고 새로고침하세요.")
        st.download_button("실험 CSV 양식 받기", EXPERIMENT_HEADER.encode("utf-8-sig"),
                           "biological_experiment.csv", "text/csv")
    note("탐구 질문　탄수화물의 종류와 미생물이 기질을 이용하는 능력에 따라 기체 생성량이 달라질 수 있을까요? "
         "이 실험으로 사람의 방귀 횟수나 복부팽만 점수를 예측하지 않습니다.")


def population():
    data = read_json(DATA / "population_summary.json")
    heading("03   /   POPULATION STUDY", "전교생 장건강 조사", ROLES[1][2], "집단 참고자료")
    corr = data.get("correlations") or {}
    stress = corr.get("스트레스 · 복부팽만") or {}
    metrics([("최종 분석", "n = " + fmt(data.get("n"), 0), ""),
             ("원응답", fmt(data.get("responses"), 0), "명"), ("분석 제외", fmt(data.get("excluded"), 0), "명"),
             ("스트레스 · 복부팽만", fmt(stress.get("rho")), "ρ")])
    corr_section({"전교생": corr})
    fit_section(data.get("fit") or {}, population=True)
    note("전교생 조사에서는 Model B가 가장 높은 조정 결정계수와 가장 낮은 AIC를 보였습니다. "
         "방귀빈도를 고려한 뒤에도 스트레스가 복부팽만에 대한 추가 정보를 제공했습니다. 상호작용을 더했을 때는 뚜렷한 개선이 없었습니다.")


def longitudinal(data):
    subjects = data["subjects"]
    heading("04   /   LONGITUDINAL ANALYSIS", "개인별 종단분석",
            "개인별 평균과 모형 적합도는 선택한 대상자 기준입니다. 상관관계는 두 사람을 나란히 비교합니다.", data["label"])
    s = subject_choice(subjects, "long_subject")
    entry = subjects[s]
    means = entry.get("means") or {}
    title(f"대상자 {s}의 {data['days']}일 평균")
    metrics([(LABELS[k], fmt(means.get(k), 4), "회" if k == "flatulence" else "점")
             for k in ("fodmap", "flatulence", "bloating", "pain", "stress")])
    with st.expander("개인평균 중심화 · 평소와의 차이를 어떻게 계산하나요?"):
        st.write("각 날짜의 FODMAP, 방귀 횟수, 스트레스에서 각각 해당 개인의 평균을 뺍니다. "
                 "양수는 평소보다 높은 날을 뜻합니다. 시간순 검증에서는 학습 기간의 평균만 사용합니다.")
        if finite(means.get("fodmap")):
            st.code(f"대상자 {s}의 중심화 FODMAP = 당일 FODMAP − {means['fodmap']:.4f}")
    corr_section({"대상자 " + k: v.get("correlations") or {} for k, v in subjects.items()})
    note("두 사람 모두 FODMAP과 방귀 횟수의 관련성이 강했습니다. 방귀 횟수와 복부팽만 사이의 관련성은 A에서 강하고 B에서 약했습니다. "
         "식이와 가스의 관계가 비슷해도 주관적 팽만감은 다르게 나타날 수 있습니다.")
    p = entry.get("poisson") or {}
    with panel("irr", f"대상자 {s}의 FODMAP과 방귀 횟수", "1단계 · 포아송 회귀　/　과식 여부 보정"):
        irr = p.get("irr")
        st.write(f"**FODMAP IRR　{fmt(irr)}**　　 p = {pvalue(p.get('p'))}")
        if finite(irr):
            st.write(f"FODMAP이 평소보다 1점 높을 때 예상 방귀 횟수는 약 {(irr-1)*100:.2f}% 증가하는 관계가 관찰되었습니다.")
        st.caption("IRR은 횟수의 비율입니다. 절편과 과식 계수가 있어야 예상 횟수를 계산할 수 있습니다.")
    fit_section(entry.get("fit") or {})


def interpretation():
    heading("08   /   RESEARCH INTERPRETATION", "연구 해석과 한계", "각 자료가 답할 수 있는 질문을 구분합니다.")
    for i, (name, role, text) in enumerate(ROLES):
        with panel(f"role{i}", name, role):
            st.write(text)
            if i == 0:
                st.caption("연구자의 정성적 관찰에 따르면 보조 실험에서는 동일한 미생물에서도 탄수화물 기질에 따라 "
                           "기체 생성량이 달라질 수 있음을 확인했습니다. 최종 측정값 등록 여부는 ‘효모 발효 실험’에서 확인하세요.")
    note("관찰자료 기반 결과이며 인과관계를 의미하지 않습니다. 실험·단면조사·종단추적 자료를 하나의 회귀모형에 합치지 않습니다.")
    title("예측 결과를 해석할 때")
    st.write("기존 A/B 종단자료는 방법 검증용 모의 자료입니다. 개인별 검증일이 7일에 그치며, 같은 기간의 오차를 사용해 모형을 선택했습니다. "
             "선택된 모형의 성능이 이후 기간이나 다른 사람에게도 유지되는지는 별도 자료로 확인해야 합니다.")
    st.write("상호작용을 포함한 모형은 기존 자료를 더 잘 설명하더라도 미래 예측오차가 더 작다고 단정할 수 없습니다. "
             "스트레스의 예측 기여도와 생물학적 기전의 증명도 구분해야 합니다.")
