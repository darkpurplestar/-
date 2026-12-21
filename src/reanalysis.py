"""Views for uploaded records, independent of saved A/B summaries."""

import json

import pandas as pd
import streamlit as st

from .data import DATA, check_days
from .exports import prediction_table, summary_table
from .interpretation import selection_text
from .care_state import register
from .followup import period_report, snapshot
from .recommendation import reliability
from .models import DISPERSION_LIMIT, DISPERSION_LOW, FEATURES, LABELS, VIF_LIMIT
from .statistics import VARIABLES, finite, person_center, strength
from .ui import error_table, fmt, metrics, note, panel, plot, table, title
from .upload import COLUMNS, default_mapping, inspect_records, map_columns, prepare_records, read_upload, split_subjects
from .validation import best_model, evaluate, reference_differences
from .visualization import correlations as correlation_chart
from .visualization import daily_series, error_path, errors_chart, predicted_path


def _connect(frame, file_key):
    mapping = default_mapping(frame)
    missing = [k for k in COLUMNS if not mapping[k]]
    legacy = {"subject", "day", "fodmap", "flatulence", "stress", "bloating"}
    if not mapping["date"] and legacy.issubset(frame) and not st.checkbox(
            "날짜 열을 직접 연결해 전체 분석하기", key="date_" + file_key):
        st.caption("이전 day 양식입니다. 시간순 검증만 진행합니다. 전체 분석에는 날짜를 포함한 새 양식을 사용하세요.")
        return frame, False
    with st.expander("파일 열 연결 · 대상자 기호는 선택 사항", expanded=bool(missing)):
        st.caption("한 파일에 여러 명이 있다면 subject에 익명 대상자 열을 연결하세요.")
        cols = st.columns(2)
        choices = [None, *frame.columns]
        for i, (key, value) in enumerate(mapping.items()):
            mapping[key] = cols[i % 2].selectbox(
                key, choices, index=choices.index(value), format_func=lambda x: x or "연결 안 함",
                key=f"mapping_{file_key}_{key}")
    if "day" not in frame and "subject" in frame and "fodmap" in frame and not mapping["date"]:
        raise ValueError("date 또는 기존 양식의 day 열이 필요합니다.")
    return map_columns(frame, mapping), True


def _quality(report):
    counts = report.counts
    title("입력 자료 검사", "행 번호는 첫 줄의 열 이름을 포함해 원본 파일 기준으로 표시합니다.")
    metrics([("원본 행", counts["rows"], "행"), ("결측값", counts["missing"], "개"),
             ("날짜 중복", counts["duplicate"], "행"), ("숫자 오류", counts["numeric"], "개"),
             ("범위 오류", counts["bounds"], "개")])
    order = "확인 불가" if report.ordered is None else ("날짜순" if report.ordered else "순서 혼재 · 날짜순 자동 정렬")
    st.caption(f"입력 순서　{order}　·　날짜 형식 오류 {counts['invalid_date']}개　·　빠진 날짜 {counts['gaps']}일")
    if report.above_recommended:
        st.info("fodmap_total 권장 범위(0~20)를 넘은 원본 행　" +
                ", ".join(map(str, report.above_recommended)) + "　·　입력한 값을 그대로 사용합니다.")
    if report.issues:
        st.warning("아래 항목을 수정한 후 다시 올려 주세요. 행을 삭제하거나 값을 대체하지 않았습니다.")
        table(["원본 행", "변수", "입력값", "확인할 내용"], report.issues)
        return False
    st.success("분석 가능한 데이터입니다.")
    return True


def _preview(frame):
    with panel("raw_preview", "일별 기록 미리보기", "날짜순으로 정렬한 개인 기록입니다. 범례를 누르면 해당 변수를 숨기거나 표시합니다."):
        metrics([("관찰일수", len(frame), "일"), ("시작일", frame.date.min().strftime("%Y-%m-%d"), ""),
                 ("종료일", frame.date.max().strftime("%Y-%m-%d"), "")])
        with st.expander("처음 5행과 마지막 5행", expanded=True):
            for label, part in [("처음 5행", frame.head()), ("마지막 5행", frame.tail())]:
                st.caption(label)
                table(COLUMNS, [[r.date.strftime("%Y-%m-%d"), *[f"{getattr(r, k):.4f}".rstrip("0").rstrip(".")
                                    for k in COLUMNS[1:]]] for r in part.itertuples()])
        plot(daily_series(frame), "raw_timeseries")
        st.caption("방귀는 하루 횟수, 나머지 항목은 점수입니다. 서로 다른 단위의 높이를 직접 비교하지 마세요.")


def _input(days, *, manual=False):
    st.download_button("일별 기록 CSV 양식", (DATA / "longitudinal_template.csv").read_text().encode("utf-8-sig"),
                       "longitudinal_template.csv", "text/csv", icon=":material/download:")
    st.caption("필수 열　" + ", ".join(COLUMNS))
    st.caption("파일명과 내용에서 개인정보를 빼세요. 최대 5 MB이며 XLSX는 압축 해제 후 32 MiB까지 지원합니다.")
    source = st.file_uploader("익명화한 연속 일별 기록 · CSV 또는 XLSX 첫 시트", type=["csv", "xlsx"],
                              key=f"diary_upload_{st.session_state.get('upload_generation', 0)}")
    if source is None:
        if manual:
            st.caption("파일을 올린 뒤 대상자와 입력 검사를 확인하고 ‘이 기록으로 분석’을 누르세요.")
        else:
            st.info("파일을 올리면 개인별 분석을 시작합니다. 저장된 A/B 통계는 ‘기존 연구 결과’에서 확인하세요.")
        return None
    df = read_upload(source.getvalue(), source.name)
    from .diary import normalize_fodmap
    normalized, mismatch = normalize_fodmap(df)
    if mismatch:
        st.warning("FODMAP 총점과 하위 점수 합계가 다른 행이 있습니다.")
        choice = st.radio("사용할 FODMAP 점수", ["선택하세요", "하위 점수 합계", "기존 총점"],
                          key="fod_choice_" + source.file_id)
        if choice == "선택하세요":
            return None
        if choice == "하위 점수 합계":
            normalized, _ = normalize_fodmap(df, True)
    df = normalized
    mapped, full = _connect(df, source.file_id)
    groups = split_subjects(mapped)
    subject = st.selectbox("검증할 대상자", list(groups)) if "subject" in mapped else next(iter(groups))
    selected = groups[subject]
    if not full:
        return check_days(selected, days), False
    report = inspect_records(selected)
    if not _quality(report):
        return None
    return prepare_records(report), True


def _save_csv(label, df, filename, key=None):
    st.download_button(label, lambda: df.to_csv(index=False).encode("utf-8-sig"), filename, "text/csv",
                       key=key, on_click="ignore")


def _reference_check(scores, subjects):
    with st.expander("기존 A/B 연구 결과와 RMSE 대조"):
        st.caption("동일한 대상자의 자료일 때만 선택하세요. 기존 연구값을 전체 과정의 예측오차로 해석하지 않습니다.")
        subject = st.selectbox("비교할 기존 대상자", list(subjects), index=None,
                               placeholder="기존 대상자 선택", key="reference_subject")
        if subject is None:
            return
        rows = reference_differences(scores, subjects[subject].get("validation") or {})
        if not rows:
            st.info("양쪽에 모두 RMSE가 있는 모형이 없습니다.")
            return
        table(["모형", f"기존 대상자 {subject}", "실측 방귀로 재계산", "절대 차이"],
              [[f"Model {m}", fmt(old), fmt(new), f"{diff:.8f}"] for m, old, new, diff in rows])
        st.caption("기존 RMSE는 소수점 6자리로 제공됐습니다. 원래 검증 절차의 세부 내용이 없어 입력 시점이나 "
                   "중심화 방식에 따라 차이가 날 수 있습니다. 기존 Model C 검증값은 제공되지 않았습니다.")


def _validation_results(result, start, days, method, subjects=None):
    scores, details, errors = result
    pipeline = method == "full_pipeline"
    if pipeline:
        st.caption("Full-pipeline validation　·　매 회차 과거 기록으로 포아송 회귀를 적합해 예측일의 FODMAP과 과식 여부로 "
                   "방귀 횟수를 추정합니다. 이 추정값을 복부팽만 모형에 넣습니다. 예측일의 실제 방귀 횟수는 사용하지 않습니다.")
    else:
        st.caption("Symptom-model validation　·　예측일의 실제 방귀 횟수와 FODMAP을 아는 상황에서 "
                   "스트레스가 추가 정보를 주는지 평가합니다.")
    for m, error in errors.items():
        label = f"Model {m}" if m in FEATURES else m
        st.warning(f"{label} 검증 제외 · {error}")
    chosen = best_model(scores)
    if not chosen:
        st.info("전체 검증일의 예측을 완료한 모형이 없어 선택을 보류합니다.")
        return
    metrics([("관찰일수", days, "일"), ("최소 학습기간", start, "일"),
             ("예측 횟수", len(details[chosen]), "회"), ("개인 최적 미래예측 모형", f"Model {chosen}", ""),
             ("최저 RMSE", fmt(scores[chosen]["rmse"]), "점")])
    note(selection_text(scores, chosen))
    for warning in reliability(scores, details, days)["warnings"]:
        st.warning(warning)
    with panel(method + "_scores", "원자료에서 계산한 미래 예측오차",
               f"Day {start+1}–{days}　·　최소 RMSE를 우선하고 동점이면 MAE가 작은 모형을 선택합니다."):
        group = {"업로드 기록": scores}
        plot(errors_chart(group, compact=True), method + "_bars")
        error_table(group)
        st.caption("당일 FODMAP과 모형별 스트레스 조건이 주어진 예측입니다. 각 회차의 평균과 계수는 전날까지의 기록만 사용합니다.")
        if subjects and not pipeline:
            _reference_check(scores, subjects)
    with panel(method + "_paths", f"날짜별 실측과 예측 · Model {chosen}"):
        plot(predicted_path(details[chosen], chosen), method + "_line")
        title("각 모형의 날짜별 예측오차", "실측 − 예측　·　양수는 과소예측, 음수는 과대예측입니다.")
        plot(error_path(details), method + "_errors")
        wide = prediction_table(scores, details, method)
        table(["날짜", "실제값", "선택 모형 예측값", "오차", "절대오차", "제곱오차"],
              [[r.date, *[fmt(v, 4) for v in (r.actual, r.selected_model_prediction, r.prediction_error,
                                               r.absolute_error, r.squared_error)]] for r in wide.itertuples()])
        _save_csv("날짜별 모형 예측값 저장", wide, "walk_forward_predictions.csv", method + "_wide")
        result = pd.concat([folds.assign(model=m, validation=method, **scores[m])
                            for m, folds in details.items()], ignore_index=True)
        with st.expander("모형별 계산 과정 · 학습 평균과 회귀계수"):
            st.caption("train_end는 학습 마지막 날, train_mean은 그날까지의 평균입니다. 중심화 값은 당일 입력에서 "
                       "학습 평균을 뺀 값입니다. beta_interaction은 중심화한 방귀와 스트레스의 곱에 적용합니다.")
            if pipeline:
                st.caption("flatulence_input은 포아송 예측값입니다. 로그 예측값에 지수함수를 적용한 뒤 반올림 없이 사용했습니다.")
            st.caption("MAE는 절대오차의 평균이며 RMSE는 제곱오차 평균의 제곱근입니다.")
            st.dataframe(result, hide_index=True)
            _save_csv("계산 과정 전체 저장", result, method + "_folds.csv")
    st.caption("모형 선택과 오차 비교에 같은 검증 기간을 사용했습니다. 이후 기간의 성능은 추가 검증이 필요합니다.")


def _num(value):
    return fmt(value, 4) if finite(value) else "계산 불가"


def _p(value):
    return str(float(value)) if finite(value) else "계산 불가"


def _descriptives(summary, corr):
    with panel("raw_describe", "개인별 기술통계", "표준편차는 표본 표준편차입니다. 과식 여부의 평균은 과식한 날의 비율입니다."):
        metrics([("관찰일 수", int(summary["bloating"]["n"]), "일"),
                 ("평균 FODMAP", fmt(summary["fodmap"]["mean"], 4), "점"),
                 ("평균 복부팽만", fmt(summary["bloating"]["mean"], 4), "점"),
                 ("과식 빈도", summary["overeating"]["frequency"], "일"),
                 ("과식 비율", fmt(summary["overeating"]["percent"], 4), "%")])
        table(["변수", "n", "평균", "표준편차", "중앙값", "최소", "최대"],
              [[label, int(summary[k]["n"]), *[_num(summary[k][v]) for v in ("mean", "std", "median", "min", "max")]]
               for k, label in VARIABLES.items()])
    with panel("raw_corr", "Spearman 순위상관", "상관계수 ρ는 방향과 크기를 나타냅니다. p값은 인과관계의 근거가 아닙니다."):
        plot(correlation_chart({"업로드 기록": corr}), "raw_spearman")
        table(["변수 쌍", "ρ", "p", "n", "관계의 크기"],
              [[k, _num(v["rho"]), _p(v["p"]), v["n"], strength(v["rho"])] for k, v in corr.items()])
        st.caption("관계의 크기는 |ρ| 기준 0.20, 0.40, 0.60, 0.80에서 나눈 설명용 범주이며 의학적 판단기준이 아닙니다.")
        st.caption("값이 일정한 변수의 상관은 계산할 수 없습니다. 반복 관측의 시간 의존성과 여러 쌍을 비교한 점을 고려하세요.")


def _poisson(stats):
    if not stats:
        return
    with panel("raw_poisson", "1단계 · 방귀 횟수 포아송 회귀", "log E(방귀 횟수) = 절편 + β₁ × 중심화 FODMAP + β₂ × 과식 여부"):
        irr = stats["coefficients"]["centered_fodmap"]["irr"]
        change = stats["fodmap_change_pct"]
        metrics([("FODMAP IRR", fmt(irr, 4), ""), ("예상 횟수 변화율", f"{change:+.4f}", "%"),
                 ("분산비", fmt(stats["dispersion"], 4), "")])
        if abs(change) < 0.00005:
            st.write("FODMAP 1점 차이에 따른 예상 방귀 횟수의 변화는 거의 없었습니다.")
        else:
            direction = "높은" if change > 0 else "낮은"
            st.write(f"과식 여부가 같을 때 개인의 평소보다 FODMAP 점수가 1점 높은 날 예상 방귀 횟수가 "
                     f"약 {abs(change):.4f}% {direction} 방향의 관계가 나타났습니다. 인과관계를 뜻하지 않습니다.")
        table(["항", "계수", "표준오차", "p", "계수 95% CI", "IRR", "IRR 95% CI"],
              [[term, fmt(v["beta"]), fmt(v["se"]), _p(v["p"]),
                f'{fmt(v["ci_low"])} ~ {fmt(v["ci_high"])}', fmt(v["irr"]),
                f'{fmt(v["irr_low"])} ~ {fmt(v["irr_high"])}'] for term, v in stats["coefficients"].items()])
        st.caption("IRR은 exp(계수)입니다. 절편의 지수값은 기준 조건의 예상 횟수입니다.")
        st.write(f'**분산 통계량　{fmt(stats["dispersion"])}**　·　Pearson χ² {fmt(stats["pearson_chi2"])} / 잔차 자유도 {stats["df_resid"]}')
        if stats["overdispersed"]:
            st.warning(f"분산 통계량이 탐색 기준 {DISPERSION_LIMIT}를 넘었습니다. 과산포 가능성이 있어 음이항 회귀(Negative Binomial)를 검토하세요. 현재 결과는 포아송 모형입니다.")
        elif stats["underdispersed"]:
            st.warning(f"분산비가 {DISPERSION_LOW} 미만이어서 과소산포 가능성이 있습니다. 포아송 모형을 유지합니다.")
        else:
            st.caption(f"분산비가 1에 가까운 범위({DISPERSION_LOW}~{DISPERSION_LIMIT})로, 포아송 분산 가정과 대체로 부합합니다.")
        st.caption("분산비 경계는 탐색용입니다. 표본이 작을 때는 판단이 달라질 수 있습니다.")


def _ols(fits, vif):
    with panel("raw_ols", "2단계 · 복부팽만 OLS 모형", "전체 기간의 적합도입니다. 계수의 표준오차와 p값은 Newey–West HAC(시차 1)를 사용합니다."):
        table(["모형", "R²", "Adjusted R²", "AIC", "BIC"],
              [[f"Model {m}", *[_num(fits.get(m, {}).get(k)) for k in ("r2", "adj_r2", "aic", "bic")]]
               for m in FEATURES])
        if fits:
            table(["모형", "항", "계수", "HAC 표준오차", "p", "95% CI"],
                  [[f"Model {m}", term, _num(v["beta"]), _num(v["se"]), _p(v["p"]),
                    f'{_num(v["ci_low"])} ~ {_num(v["ci_high"])}']
                   for m, fit in fits.items() for term, v in fit["coefficients"].items()])
        st.caption("Model C의 상호작용 항은 중심화 방귀 횟수와 중심화 스트레스의 곱입니다.")
        title("다중공선성 · VIF", f"VIF가 {VIF_LIMIT:g} 이상인 항을 점검합니다. 무한대(∞)는 완전한 선형 종속을 뜻합니다.")
        rows = []
        for m, items in vif.items():
            for k, value in items.items():
                rows.append([f"Model {m}", LABELS[k], "∞" if value == float("inf") else _num(value),
                             "높음" if value is not None and value >= VIF_LIMIT else ""])
        if rows:
            table(["모형", "항", "VIF", "점검"], rows)
        if any(row[-1] for row in rows):
            st.warning("FODMAP과 방귀의 관련성이 강할 때의 해석 주의사항\n\n"
                       "“FODMAP과 방귀가 강하게 연관되어 있어 개별 회귀계수는 다중공선성의 영향을 받을 수 있습니다. "
                       "음의 FODMAP 계수를 FODMAP이 증상을 감소시킨다는 인과효과로 해석해서는 안 됩니다.”")
            st.caption("VIF는 다른 설명변수 전체와의 관계를 반영합니다. 두 변수 간 관련성은 위 상관표와 함께 확인하세요.")


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, float) and not finite(value):
        return "Infinity" if value == float("inf") else None
    return value


def _full_period(frame, report=None, model_guide=None):
    centered = person_center(frame)
    results = report if report is not None else period_report(frame, centered)
    title("전체 관찰 기간 분석", "업로드한 개인 기록 전체로 계산합니다. 이 평균과 계수는 시간순 검증에 사용하지 않습니다.")
    _descriptives(results["descriptive"], results["spearman"])
    if model_guide:
        model_guide()
    for name, error in results["errors"].items():
        st.warning(f"{name} · {error}")
    _poisson(results["poisson"])
    _ols(results["fit"], results["vif"])
    with st.expander("원자료와 개인평균 중심화 열 확인"):
        cols = [*COLUMNS, "centered_fodmap", "centered_flatulence", "centered_stress"]
        values = centered[cols]
        st.dataframe(values, hide_index=True)
        _save_csv("중심화 자료 저장", values, "centered.csv")
    report = results
    st.download_button("기술통계·상관·회귀 결과 저장 (JSON)",
                       lambda: json.dumps(_json_safe(report), ensure_ascii=False, indent=2, allow_nan=False),
                       "individual_analysis.json", "application/json")
    return report


def uploaded_validation(start, days, subjects=None, destinations=None):
    with panel("upload", "개인별 원자료 재분석", "업로드한 개인 기록을 직접 분석합니다. 기존 통계와 예측 계수 파일은 변경하지 않습니다."):
        try:
            record = _input(days)
        except (ValueError, UnicodeError, OSError) as exc:
            st.warning(f"입력 자료 확인 필요 · {exc}")
            return
    if record is None:
        return
    frame, full = record
    if full:
        _preview(frame)
    n = len(frame)
    if full and n <= 21:
        st.warning("개인별 단기 종단자료에 기반한 탐색적 결과입니다. 표본이 작기 때문에 회귀계수와 모델 선택은 추가 기록에 따라 변할 수 있습니다.")
    validations = {}
    if n <= start:
        st.info(f"미래예측 검증을 수행하기 위한 기록이 부족합니다. {start}일 학습 후 예측하려면 최소 {start+1}일이 필요합니다.")
    elif full:
        if n < 21:
            st.warning(f"검증이 {n-start}회뿐이라 결과가 불안정할 수 있습니다. 21일 이상 기록을 권장합니다.")
        next_step = st.container()
        observed, pipeline = st.tabs(["방귀 실측값 사용", "전체 과정 · 방귀 예측값 사용"])
        for tab, method in [(observed, "symptom_model"), (pipeline, "full_pipeline")]:
            with tab:
                validations[method] = evaluate(frame, start, n, pipeline=method == "full_pipeline")
                _validation_results(validations[method], start, n, method, subjects)
    else:
        validations["symptom_model"] = evaluate(frame, start, n)
        _validation_results(validations["symptom_model"], start, n, "symptom_model", subjects)

    report = _full_period(frame) if full else None
    if full:
        saved = snapshot(frame, report, validations)
        register(saved)
        if saved.profile is not None:
            with next_step:
                st.success("이 기록의 분석 결과를 현재 세션의 개인별 예측과 반응지도에 연결했습니다.")
                st.caption("여러 사람을 분석할 때는 대상자를 한 명씩 선택하세요. 완료한 기록은 화면을 이동해도 유지되며 새로고침하면 초기화됩니다.")
                if destinations:
                    for col, dest in zip(st.columns(len(destinations)), destinations):
                        with col:
                            st.page_link(dest, width="stretch")
    if not full:
        with st.expander("개인평균 중심화 자료 보기"):
            st.dataframe(person_center(frame)[["day", "centered_fodmap", "centered_flatulence", "centered_stress"]],
                         hide_index=True)
    _save_csv("분석 요약 저장 (CSV)", summary_table(report, validations), "analysis_summary.csv")
    st.caption("요약 CSV의 validation 열에서 symptom_model은 실측 방귀, full_pipeline은 예상 방귀를 사용한 결과입니다.")
