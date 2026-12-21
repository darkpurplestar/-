"""Public landing page using the supplied illustrative images."""

from base64 import b64encode
from pathlib import Path

import streamlit as st


def render(status_page, validation_page, map_page, overview_page):
    assets = Path(__file__).resolve().parents[1] / "assets"
    brain = b64encode((assets / "brain.png").read_bytes()).decode("ascii")
    gut = b64encode((assets / "microbiome.png").read_bytes()).decode("ascii")
    st.html(assets / "home.css")
    st.html('<div class="lab-masthead"><span>GUT–BRAIN LAB</span><span>개인별 장 건강 연구실</span></div>')
    with st.container(key="lab_hero"):
        st.html(f'''<section class="lab-hero">
          <div class="lab-copy"><p class="lab-eyebrow">장과 뇌, 나의 기록으로 연결하다</p>
          <h1>몸이 보내는 신호를<br><em>이해하는 시간.</em></h1>
          <p class="lab-lead">식사, 스트레스, 그리고 복부팽만.<br>매일의 기록에서 나만의 패턴을 발견하세요.</p>
          <div class="lab-topics"><span>식이</span><span>가스</span><span>스트레스</span></div></div>
          <div class="lab-art">
            <figure class="lab-brain"><img src="data:image/png;base64,{brain}" alt="푸른 신경 신호로 표현한 뇌 일러스트"><figcaption>BRAIN <span>스트레스 · 감각</span></figcaption></figure>
            <div class="lab-connection" aria-hidden="true"><span></span><b>↕</b><span></span></div>
            <figure class="lab-gut"><img src="data:image/png;base64,{gut}" alt="장내 미생물을 표현한 참고 일러스트"><figcaption>MICROBIOME <span>장내 환경</span></figcaption></figure>
          </div></section>''')
        with st.container(key="lab_actions"):
            left, right = st.columns([1, 1])
            if left.button("현재 상태 입력하기", type="primary", icon=":material/arrow_forward:", width="stretch"):
                st.switch_page(status_page)
            right.page_link(validation_page, label="내 일지 분석하기", icon=":material/upload_file:", width="stretch")
        st.html('<p class="lab-hint">파일 없이 문진부터 시작할 수 있습니다. 개인 예측은 15일 이상, 21일 이상 기록을 권장합니다.</p>')
    st.html('<div class="lab-section"><h2>기록에서 발견하는 나의 패턴</h2><p>현재 상태부터 조건별 예측, 이후 변화까지.</p></div>')
    columns = st.columns(3)
    cards = [
        ("내 몸의 현재 상태", "복통과 팽만, 생활습관과 위험신호를 함께 확인하세요.", status_page, "문진 시작", "cyan"),
        ("나를 위한 예측모형", "개인의 일지로 Model A·B·C의 예측오차를 비교하세요.", validation_page, "분석 살펴보기", "blue"),
        ("장–뇌 반응지도", "식사와 스트레스 조건을 바꿔 예상 팽만의 차이를 살펴보세요.", map_page, "반응지도 열기", "amber"),
    ]
    for column, (title, detail, page, label, color) in zip(columns, cards):
        with column, st.container(key="lab_feature_" + color):
            st.html(f'<article class="lab-feature {color}"><h3>{title}</h3><p>{detail}</p></article>')
            st.page_link(page, label=label, icon=":material/arrow_forward:", width="stretch")
    with st.expander("연구 정보와 개인정보 안내"):
        st.write("이미지는 생리학적 배경을 보여주는 참고 일러스트이며, 사용자의 검사 결과가 아닙니다. 연구·교육 목적의 도구입니다. 본인의 익명 기록만 사용하세요. 입력한 개인 자료는 현재 세션에서 처리합니다.")
        st.write("공용 기기에서는 사용 후 ‘내 기록 비우기’를 누르고 탭을 닫으세요. 기존 A/B 자료는 연구용 데모입니다.")
        st.page_link(overview_page, label="연구 개요 보기")
