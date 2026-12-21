"""Daily entry and export helpers. Draft records live in the Streamlit session."""
from io import BytesIO

import pandas as pd
import streamlit as st

from .upload import COLUMNS

FOD = ("fructan", "gos", "lactose", "excess_fructose", "polyol")
FOOD = ("프럭탄 · 밀·양파·마늘", "GOS · 콩류", "유당 · 우유·아이스크림",
        "과당 과잉 · 사과·배·꿀", "폴리올 · 소르비톨·자일리톨")
BRISTOL = ("딱딱한 알갱이", "울퉁불퉁한 소시지", "표면에 갈라진 소시지", "매끈하고 부드러운 소시지",
           "경계가 뚜렷한 부드러운 덩어리", "가장자리가 흐트러진 무른 변", "완전한 물변")
EXAMPLE = pd.DataFrame([
    ["2026-12-01", 8, 14, 5, 3, 6, 0, 1, 4],
    ["2026-12-02", 11, 17, 7, 5, 8, 1, 2, 6],
    ["2026-12-03", 5, 9, 3, 2, 3, 0, 1, 4],
], columns=COLUMNS)
LABELS = ("날짜", "FODMAP", "방귀", "팽만", "복통", "스트레스", "과식", "배변", "Bristol")


def normalize_fodmap(frame, prefer_components=False):
    """Validate optional exposure scores; caller explicitly resolves mismatches."""
    present = [c for c in FOD if c in frame]
    if not present:
        return frame, []
    if len(present) != len(FOD):
        raise ValueError("FODMAP 하위 열 5개를 모두 포함하세요.")
    scores = frame[list(FOD)].apply(pd.to_numeric, errors="coerce")
    if not ((scores >= 0) & (scores <= 4) & (scores % 1 == 0)).all().all():
        raise ValueError("FODMAP 하위 점수는 각각 0~4 정수여야 합니다.")
    total = scores.sum(axis=1)
    mismatch = [] if "fodmap_total" not in frame else list(frame.index[
        pd.to_numeric(frame["fodmap_total"], errors="coerce").ne(total)])
    result = frame.copy()
    if "fodmap_total" not in frame or prefer_components:
        result["fodmap_total"] = total
    return result, mismatch


def workbook(frame):
    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="일별 기록")
    return out.getvalue()


def downloads(frame, prefix):
    a, b = st.columns(2)
    a.download_button("CSV 다운로드", frame.to_csv(index=False).encode("utf-8-sig"),
                      prefix + ".csv", "text/csv", key=prefix + "_csv")
    b.download_button("XLSX 다운로드", workbook(frame), prefix + ".xlsx",
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=prefix + "_xlsx")


def show_guide():
    st.caption("입력 예시 · 설명을 위한 가상 값이며 연구자료나 평균값이 아닙니다.")
    st.dataframe(EXAMPLE.rename(columns=dict(zip(COLUMNS, LABELS))), hide_index=True)
    st.markdown("**날짜**는 YYYY-MM-DD로 하루 한 행씩 기록하세요. **방귀**는 0 이상 정수로 적습니다.")
    st.caption("완벽한 횟수보다 매일 같은 기준으로 기록하는 것이 중요합니다.")
    st.markdown("**팽만·복통·스트레스**는 0~10점입니다. 0은 없음, 1~3은 낮음·경미, "
                "4~6은 중간, 7~9는 높음·심함, 10은 매우 심함입니다. "
                "팽만은 배 크기보다 느끼는 더부룩함을, 스트레스는 하루 평균을 기록하세요.")
    st.markdown("**과식**은 평소보다 명확히 많이 먹었거나 식후 불편할 정도였으면 예로 표시하세요. "
                "**배변**은 하루 총횟수이며 0 이상 정수입니다.")
    for i, label in enumerate(BRISTOL, 1):
        st.caption(f"{i}형 · {label}")
    st.caption("여러 형태라면 가장 대표적이거나 증상이 가장 심했던 형태를 고르세요. "
               "임상적 IBS 아형 판정용 정밀 배변일지는 아닙니다.")
    st.markdown("**FODMAP**은 다섯 범주의 하루 섭취량을 각각 0 거의 없음, 1 소량, 2 보통, "
                "3 많은 편, 4 매우 많음으로 기록해 합산합니다. 개인 기록용 노출 점수입니다.")
    for label in FOOD:
        st.caption(label)


def editor():
    st.subheader("하루 장 건강 기록표")
    with st.expander("입력 기준과 예시 보기"):
        show_guide()
        downloads(EXAMPLE, "입력예시_가상자료")
    blank = pd.DataFrame(columns=COLUMNS)
    with st.expander("빈 양식 다운로드"):
        downloads(blank, "daily_template")
        st.caption("선택 확장 열 · " + ", ".join(FOD))
        downloads(pd.DataFrame(columns=[*COLUMNS, *FOD]), "daily_extended_template")
    state = st.session_state
    rows = state.setdefault("daily_draft", {})
    n = len(rows)
    st.write(f"현재 {n}일 기록됨")
    st.progress(min(n / 30, 1.0))
    st.caption("0일 → 15일 예비 검증 → 21일 기본 비교 → 30일+ 비교에 도움")
    if n < 15:
        st.info("시간순 예측을 시작하려면 최소 15일이 필요합니다. 21일 이상을 권장합니다.")
    elif n < 21:
        st.warning("검증일이 적습니다. 21일 이상 기록을 권장합니다.")
    editing = state.get("daily_edit")
    initial = rows.get(editing, {})
    revision = state.get("daily_revision", 0)
    imported = st.file_uploader("기존 기록 불러오기", type=["csv", "xlsx"], key=f"daily_import_{revision}")
    if imported is not None and st.button("불러온 기록 추가", key=f"daily_load_{revision}"):
        from .upload import read_upload, inspect_records
        try:
            data, mismatch = normalize_fodmap(read_upload(imported.getvalue(), imported.name))
            if mismatch:
                st.warning("총점과 하위 점수가 다릅니다. 하위 점수 합계를 사용할지 확인하세요.")
                state["daily_pending"] = normalize_fodmap(data, True)[0]
            else:
                state["daily_pending"] = data
        except (ValueError, UnicodeError) as exc:
            st.error(str(exc))
    pending = state.get("daily_pending")
    if pending is not None:
        if st.button("불러온 기록 확인 및 병합"):
            report = inspect_records(pending)
            if report.issues:
                st.warning("날짜 중복, 누락 및 입력 범위를 확인하세요.")
            elif any(str(d.date()) in rows for d in report.frame.date):
                st.warning("기존 기록과 날짜가 겹칩니다. 해당 날짜를 먼저 삭제하세요.")
            else:
                for r in report.frame.to_dict("records"):
                    r["date"] = str(r["date"].date())
                    rows[r["date"]] = r
                state.pop("daily_pending", None)
                state["daily_revision"] = revision + 1
                st.rerun()
        if st.button("불러오기 취소"):
            state.pop("daily_pending", None)
            st.rerun()
    with st.container(key=f"daily_form_{revision}"):
        date = st.date_input("날짜", value=pd.Timestamp(editing).date() if editing else None)
        st.markdown("**FODMAP · 범주별 섭취 점수**")
        food = {k: st.number_input(label, 0, 4, value=int(initial.get(k, 0)), step=1)
                for k, label in zip(FOD, FOOD)}
        st.write(f"총점 자동 계산 · {sum(food.values())}/20")
        gas = st.number_input("방귀 횟수", min_value=0, value=int(initial.get("flatulence", 0)), step=1)
        st.caption("완벽한 횟수보다 매일 같은 기준으로 기록하는 것이 중요합니다.")
        scores = {k: st.slider(label, 0, 10, int(initial.get(k, 0))) for k, label in
                  [("bloating", "복부팽만 · 느끼는 더부룩함"), ("pain", "복통"), ("stress", "스트레스 · 하루 평균")]}
        over = st.radio("과식 여부", ["아니오", "예"], horizontal=True,
                        index=int(initial.get("overeating", 0)))
        st.caption("평소보다 명확히 많이 먹었거나 식후 불편할 정도로 먹은 경우입니다.")
        bowel = st.number_input("배변 횟수", min_value=0, value=int(initial.get("bowel_movement", 0)), step=1)
        bristol = st.selectbox("Bristol 변 형태", range(1, 8), index=int(initial.get("bristol", 4))-1,
                               format_func=lambda i: f"{i}형 · {BRISTOL[i-1]}")
        saved = st.button("수정 저장" if editing else "오늘 기록 저장")
    if saved:
        key = str(date) if date else None
        if not key:
            st.warning("날짜를 선택하세요.")
        elif key in rows and key != editing:
            st.warning("같은 날짜가 있습니다. 아래에서 해당 날짜를 수정하세요.")
        else:
            if editing and editing != key:
                rows.pop(editing, None)
            rows[key] = dict(date=key, fodmap_total=sum(food.values()), flatulence=gas,
                             **scores, overeating=int(over == "예"), bowel_movement=bowel,
                             bristol=bristol, **food)
            state.pop("daily_edit", None)
            state["daily_revision"] = revision + 1
            st.rerun()
    if rows:
        frame = pd.DataFrame([rows[k] for k in sorted(rows)])
        st.dataframe(frame[list(COLUMNS)].rename(columns=dict(zip(COLUMNS, LABELS))), hide_index=True)
        downloads(frame[list(COLUMNS)], "daily_records")
        if all(k in frame and frame[k].notna().all() for k in FOD):
            downloads(frame[[*COLUMNS, *FOD]], "daily_records_extended")
        if st.button("이 일지로 개인 분석"):
            from .upload import inspect_records, prepare_records
            from .followup import analyze
            from .care_state import register
            try:
                prepared = prepare_records(inspect_records(frame))
                register(analyze(prepared))
                st.success("개인 분석에 연결했습니다. 15일 이상 기록을 권장합니다.")
            except ValueError as exc:
                st.warning(str(exc))
        target = st.selectbox("수정 또는 삭제할 날짜", sorted(rows))
        a, b = st.columns(2)
        if a.button("선택 날짜 수정"):
            state["daily_edit"] = target
            state["daily_revision"] = revision + 1
            st.rerun()
        if b.button("선택 날짜 삭제"):
            rows.pop(target)
            state.pop("daily_edit", None)
            state["daily_revision"] = revision + 1
            st.rerun()
        if st.checkbox("전체 기록 초기화 확인") and st.button("전체 기록 초기화"):
            state.pop("daily_draft", None)
            state.pop("daily_edit", None)
            state["daily_revision"] = revision + 1
            st.rerun()
        st.caption("분석하려면 CSV를 내려받아 아래 개인 일별 기록 연결에 올리세요.")
