"""Exercise the actual page links, including state retention and version switching."""

from datetime import timedelta

import pytest
from streamlit.testing.v1 import AppTest

from src.clinical_screening import ALERT
from src.data import ROOT
from src.interpretation import DISCLAIMER


def go(app, label):
    link = next(p for p in app.sidebar.get("page_link") if p.proto.label == label)
    # Callable st.Page entries do not have file paths. Use the registered link target.
    app._page_hash = link.proto.page_script_hash
    app.run()
    assert not app.exception
    assert any(DISCLAIMER in el.proto.body for el in app.get("html"))


def press(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception
    assert not any("자료를 표시할 수 없습니다" in el.value for el in app.warning)


def upload(app, rows):
    app.file_uploader[0].set_value(("diary.csv", rows.to_csv(index=False).encode(), "text/csv")).run()
    press(app, "이 기록으로 분석")
    return app.session_state["active_profile"]


@pytest.fixture
def app():
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    go(a, "현재 장 건강 상태 평가")
    return a


def test_guest_safety_carries_only_on_confirmation(app, rows):
    app.checkbox[0].check().run()
    assert ALERT in app.error[0].value
    key = upload(app, rows)
    press(app, "파일 연결 전 작성한 문진을 이 사람에게 적용")
    assert app.session_state["questionnaires"][key]["screen"].flags == ("bleeding",)
    go(app, "개인 증상 패턴과 권고")
    assert len(app.error) == 1 and ALERT in app.error[0].value
    assert any("검증 RMSE" in el.proto.body for el in app.get("html"))
    assert not any("페퍼민트" in el.value for el in app.markdown)
    go(app, "개인 통계분석")
    assert ALERT in app.error[0].value and len(app.get("plotly_chart")) == 8
    go(app, "현재 장 건강 상태 평가")
    second = upload(app, rows.assign(subject="other"))
    assert key != second and not app.error
    assert not app.session_state["questionnaires"][second]["screen"].reviewed
    press(app, "세션의 개인 분석 결과 비우기")
    assert "diaries" not in app.session_state and "personal_profiles" not in app.session_state
    assert app.file_uploader[0].value is None


def test_two_sessions_same_filename_and_subject(app, rows):
    first = upload(app, rows.assign(subject="sample"))
    app.checkbox[0].check().run()
    assert ALERT in app.error[0].value
    other = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    go(other, "현재 장 건강 상태 평가")
    assert "diaries" not in other.session_state and "personal_profiles" not in other.session_state
    assert other.file_uploader[0].value is None and not other.checkbox[0].value
    second = upload(other, rows.assign(subject="sample", flatulence=rows.flatulence + 10))
    assert first != second and not other.error
    for instance, key in [(app, first), (other, second)]:
        go(instance, "개인 통계분석")
        assert list(instance.session_state["diaries"]) == [key]
        assert list(instance.session_state["personal_profiles"]) == [key]
    press(app, "내 기록 비우기")
    assert all(k not in app.session_state for k in ("diaries", "personal_profiles", "questionnaires", "active_profile"))
    go(other, "개인별 예측")
    assert other.session_state["active_profile"] == second and not other.error
    assert other.session_state["diaries"][second].frame.flatulence.min() == 10


def test_followup_reaches_personal_forecast(app, rows):
    key = upload(app, rows)
    next(c for c in app.checkbox if "해당 사항이 없습니다" in c.label).check().run()
    go(app, "권고 후 추적평가")
    app.text_input[0].set_value("식사 시간 기록")
    app.radio[0].set_value(3).run()
    press(app, "조치와 기간 저장")
    for i in range(3):
        for field in app.number_input:
            field.set_value(i+1)
        app.selectbox[1].select(0)
        app.selectbox[2].select(4)
        press(app, "이 날짜 기록 저장")
    assert app.session_state["plans"][key]["frame"].date.iloc[-1] == rows.date.max()+timedelta(days=3)
    press(app, "통합 기록으로 재분석·재학습")
    updated = app.session_state["active_profile"]
    assert updated != key and len(app.session_state["diaries"][updated].frame) == 24
    assert not app.session_state["questionnaires"][updated]["screen"].reviewed
    for page, charts in [("개인별 예측", 5), ("장–뇌 반응지도", 4)]:
        go(app, page)
        assert app.selectbox[0].value == updated
        assert len(app.get("plotly_chart")) == charts


def test_short_diary_safety_and_new_version(app, rows):
    upload(app, rows.iloc[:14])
    go(app, "개인 증상 패턴과 권고")
    assert app.subheader[0].value == "불명확/자료부족"
    app.number_input[0].set_value(9.).run()
    assert ALERT in app.error[0].value
    go(app, "권고 후 추적평가")
    app.text_input[0].set_value("의료진 상담")
    app.radio[0].set_value("직접 설정").run()
    app.number_input[0].set_value(1)
    press(app, "조치와 기간 저장")
    for field in app.number_input[1:]:
        field.set_value(2)
    app.selectbox[1].select(0)
    app.selectbox[2].select(4)
    press(app, "이 날짜 기록 저장")
    press(app, "통합 기록으로 재분석·재학습")
    assert app.session_state["personal_profiles"][app.session_state["active_profile"]]["days"] == 15


def test_original_upload_connects_to_care_and_preserves_mode(app, rows):
    go(app, "시간순 예측 검증")
    app.file_uploader[0].set_value(("new.csv", rows.to_csv(index=False).encode(), "text/csv")).run()
    assert not app.exception
    key = app.session_state["active_profile"]
    go(app, "현재 장 건강 상태 평가")
    assert app.session_state["active_profile"] == key
    next(c for c in app.checkbox if "해당 사항이 없습니다" in c.label).check().run()
    go(app, "개인별 예측")
    app.get("button_group")[0].set_value("symptom_model").run()
    app.number_input[0].set_value(4).run()
    go(app, "개인 증상 패턴과 권고")
    assert app.get("button_group")[0].value == "symptom_model"
    assert app.number_input[-1].value == 4 and app.subheader
    assert not app.error


def test_axis_panel_and_safety(app, rows):
    from src.care_ui import LIMIT_5HT
    assert any(i.value == LIMIT_5HT for i in app.info)
    app.selectbox[0].select("성인").run()
    assert any("월평균 복통 또는 복부 불편감" in el.label for el in app.number_input)
    upload(app, rows.assign(bristol=7))
    press(app, "파일 연결 전 작성한 문진을 이 사람에게 적용")
    go(app, "개인 증상 패턴과 권고")
    assert any(i.value == LIMIT_5HT for i in app.info)
    assert any("긴박변" in m.value for m in app.markdown)
    assert not any("5-HT3" in m.value for m in app.markdown)
    assert not any("저위험" in ex.label for ex in app.expander)

    go(app, "현재 장 건강 상태 평가")
    next(c for c in app.checkbox if "해당 사항이 없습니다" in c.label).check().run()
    go(app, "개인 증상 패턴과 권고")
    assert any("저위험" in ex.label for ex in app.expander)
    assert any("5-HT3" in m.value for m in app.markdown)
