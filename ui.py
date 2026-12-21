"""Shared view components. Statistical values come from the data files."""

from contextlib import contextmanager
from base64 import b64encode
from functools import lru_cache
from pathlib import Path
from decimal import Decimal
from html import escape

import streamlit as st

from . import visualization as viz
from .interpretation import stress_change
from .models import FEATURES, LABELS
from .statistics import finite
from .validation import best_model


def fmt(number, places=6):
    return f"{number:.{places}f}" if finite(number) else "미제공"


def pvalue(number):
    if not finite(number):
        return "미제공"
    if number < 0.000001:
        return f"{number:.5g}"
    places = max(6, -Decimal(str(number)).as_tuple().exponent)
    return f"{number:.{places}f}"


@lru_cache(maxsize=1)
def heading_art():
    """Cache only bundled, public illustrations; never personal records."""
    assets = Path(__file__).resolve().parents[1] / "assets"
    return '<div class="heading-art" aria-hidden="true">' + ''.join(
        f'<img alt="" src="data:image/png;base64,{b64encode((assets / name).read_bytes()).decode("ascii")}">'
        for name in ("brain.png", "microbiome.png")) + '</div>'


def heading(kicker, title, description, label="연구용 프로토타입"):
    st.html(f'<div class="headline"><div><div class="kicker">{kicker}</div>'
            f'<h1>{title}</h1></div>{heading_art()}<span class="flag">{escape(label)}</span></div>'
            f'<div class="lead">{description}</div>')


def title(text, sub=""):
    st.html(f'<div class="title">{text}</div><div class="caption">{sub}</div>')


@contextmanager
def panel(key, text="", sub=""):
    with st.container(key="card_" + key, border=True):
        if text:
            title(text, sub)
        yield


def note(text):
    st.html(f'<div class="note">{text}</div>')


def metrics(items):
    cards = "".join(f'<div class="panel"><div class="caption">{name}</div>'
                    f'<div class="value">{value}<span>{unit}</span></div></div>'
                    for name, value, unit in items)
    st.html(f'<div class="metric-grid">{cards}</div>')


def table(headers, rows):
    head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) +
                   "</tr>" for row in rows)
    st.html(f'<div class="tbl"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def plot(fig, key):
    if not any(len(t.y) for t in fig.data if t.y is not None):
        st.info("그래프에 표시할 측정값이 없습니다.")
        return
    st.plotly_chart(fig, theme=None, key=key, width="stretch",
                    config={"displayModeBar": False, "responsive": True})


def pick(subject, scores):
    model = best_model(scores)
    if not model:
        st.info(f"대상자 {subject} · 모형을 선택할 RMSE가 없습니다.")
        return
    color = viz.COLORS[model]
    score = fmt(scores[model]["rmse"])
    st.html(f'<div class="panel"><div class="caption"><b>대상자 {escape(subject)}</b>　/　최저 RMSE</div>'
            f'<div class="pick"><div class="value" style="color:{color}">Model {model}</div>'
            f'<div class="value">{score}</div></div>'
            f'<div class="caption">{stress_change(scores)}</div></div>')


def subject_choice(subjects, key):
    return st.segmented_control("대상자 선택", list(subjects), default=next(iter(subjects)),
                                format_func=lambda x: "대상자 " + x, required=True,
                                key=key, label_visibility="collapsed")


def feature_text(model, population=False):
    return " + ".join(LABELS[k] for k in FEATURES[model] if not population or k != "fodmap")


def fit_section(stats, population=False):
    with panel("fit", "복부팽만 모형 적합도", "같은 자료에서 비교한 설명력과 적합도입니다. 미래 예측오차는 별도로 평가합니다."):
        for col, field, label in zip(st.columns(2), ["adj_r2", "aic"],
                                     ["Adjusted R²  ·  높을수록 좋음", "AIC  ·  낮을수록 좋음"]):
            with col:
                st.caption(label)
                plot(viz.fit_chart(stats, field), field)
        rows = []
        for m in FEATURES:
            item = stats.get(m) or {}
            row = [f"Model {m}", feature_text(m, population), fmt(item.get("adj_r2")), fmt(item.get("aic"))]
            if population:
                row.append(pvalue(item.get("p_change")) if m != "A" else "기준 모형")
            rows.append(row)
        table(["모형", "설명변수", "Adjusted R²", "AIC"] + (["이전 모형 대비 p"] if population else []), rows)


def corr_section(series):
    with panel("correlation", "Spearman 순위상관", "ρ는 관련성의 방향과 크기를 나타냅니다. p값은 상관이 없다는 가정 아래 관찰 결과가 얼마나 드문지 나타냅니다."):
        plot(viz.correlations(series), "rho")
        keys = dict.fromkeys(key for data in series.values() for key in data)
        rows = []
        for key in keys:
            row = [key]
            for stats in series.values():
                entry = stats.get(key) or {}
                row.extend([fmt(entry.get("rho")), pvalue(entry.get("p"))])
            rows.append(row)
        if rows:
            table(["변수 쌍"] + [f"{s} {t}" for s in series for t in ("ρ", "p")], rows)
        st.caption("작은 p값이 큰 효과를 뜻하지는 않습니다. 반복 측정에서는 날짜 간 의존성도 고려해야 합니다.")


def error_table(group):
    rows = []
    for label, scores in group.items():
        selected = best_model(scores)
        for m in FEATURES:
            item = scores.get(m) or {}
            status = "선택" if m == selected else ("비교" if finite(item.get("rmse")) else "평가 대기")
            rows.append([label, "Model " + m, feature_text(m), fmt(item.get("mae")), fmt(item.get("rmse")), status])
    table(["대상자", "모형", "설명변수", "MAE", "RMSE", "판정"], rows)
