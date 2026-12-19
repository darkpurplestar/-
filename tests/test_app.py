import pytest
from streamlit.testing.v1 import AppTest

from src.data import ROOT


def assert_rendered(app, chart_count):
    assert not app.exception
    assert not app.warning
    assert len(app.get("plotly_chart")) == chart_count


def test_overview():
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=45)
    assert_rendered(app, 0)
    assert any("의사의 진료를 대체하지 않습니다" in el.proto.body for el in app.get("html"))
    assert any("현재 상태 입력하기" == b.label for b in app.button)
    app._page_hash = next(p.proto.page_script_hash for p in app.sidebar.get("page_link")
                          if p.proto.label == "연구 개요")
    app.run(timeout=45)
    assert_rendered(app, 1)
    assert any("연구용 데모 데이터" in el.proto.body for el in app.get("html"))


@pytest.mark.parametrize("view,count", [
    ("study.biological()", 0), ("study.population()", 3), ("study.longitudinal(data)", 3),
    ("prediction.validation(data)", 1), ("prediction.personal(data)", 0),
    ("prediction.response(data)", 0), ("study.interpretation()", 0),
])
def test_view(view, count):
    source = ("from src import study, prediction\nfrom src.data import DATA, read_json\n"
              "data = read_json(DATA / 'longitudinal_summary.json')\n" + view)
    app = AppTest.from_string(source).run(timeout=45)
    assert_rendered(app, count)
    if "personal" in view or "response" in view:
        assert any(msg.value == "Model coefficients not yet loaded" for msg in app.info)
