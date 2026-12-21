"""Plotly figures. Missing measurements never become zero-height bars."""

import numpy as np
import plotly.graph_objects as go

from .data import EXPERIMENT
from .models import FEATURES
from .statistics import finite

TEAL = "#65d9d0"
BLUE = "#80a7ff"
PURPLE = "#c79af0"
COLORS = {"A": TEAL, "B": BLUE, "C": PURPLE}
INK = "#dceafa"
GRID = "#2a4056"


def base(fig, height, legend=True):
    fig.update_layout(
        template="plotly_dark", height=height, showlegend=legend,
        font=dict(family="Segoe UI, Malgun Gothic, sans-serif", color=INK, size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=6, r=12, t=42 if legend else 16, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.015, x=0),
        hoverlabel=dict(bgcolor="#142b43", font_color="#e9f2ff"), bargap=.32, bargroupgap=.14,
    )
    fig.update_xaxes(automargin=True, showgrid=False, fixedrange=True)
    fig.update_yaxes(automargin=True, gridcolor=GRID, fixedrange=True, zerolinecolor=GRID)
    return fig


def errors_chart(group, compact=False):
    fig = go.Figure()
    values = []
    for m, color in COLORS.items():
        pairs = [(label, (stats.get(m) or {}).get("rmse")) for label, stats in group.items()]
        pairs = [(s, v) for s, v in pairs if finite(v) and v >= 0]
        if not pairs:
            continue
        values.extend(v for _, v in pairs)
        fig.add_bar(name=f"Model {m}", x=[s for s, _ in pairs], y=[v for _, v in pairs],
                    marker_color=color, marker_cornerradius=5,
                    texttemplate="<b>%{y:.6f}</b>", textposition="outside",
                    cliponaxis=False, textfont=dict(size=14, color=INK),
                    hovertemplate="%{x}<br>RMSE  %{y:.6f}")
    base(fig, 284 if compact else 390)
    fig.update_layout(barmode="group", bargap=.40, bargroupgap=.10)
    fig.update_yaxes(range=[0, (max(values, default=0) or 1) * 1.23],
                     title_text="RMSE", tickformat=".2f")
    fig.update_xaxes(tickfont_size=14)
    return fig


def correlations(series):
    fig = go.Figure()
    for name, stats in series.items():
        items = [(k, v.get("rho")) for k, v in stats.items() if v and finite(v.get("rho"))]
        fig.add_bar(name=name, y=[k for k, _ in items], x=[v for _, v in items],
                    orientation="h", texttemplate="%{x:.6f}", textposition="outside",
                    marker_color=COLORS.get(name[-1], TEAL), marker_cornerradius=4,
                    hovertemplate="%{y}<br>Spearman ρ  %{x:.6f}", cliponaxis=False)
    base(fig, 340, len(series) > 1)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="outside", tickcolor="white")
    fig.update_xaxes(title_text="Spearman ρ", showgrid=True, gridcolor=GRID,
                     rangemode="tozero", zerolinecolor=GRID)
    fig.update_layout(margin_r=76, bargap=.24, bargroupgap=.08)
    return fig


def fit_chart(stats, field):
    items = [(m, (stats.get(m) or {}).get(field)) for m in FEATURES]
    items = [(m, v) for m, v in items if finite(v)]
    fig = go.Figure(go.Bar(x=["Model " + m for m, _ in items], y=[v for _, v in items],
                           marker_color=[COLORS[m] for m, _ in items], marker_cornerradius=4,
                           texttemplate="%{y:.6f}", textposition="outside", cliponaxis=False,
                           hovertemplate="%{x}<br>%{y:.6f}<extra></extra>"))
    return base(fig, 235, False).update_layout(margin_t=30, bargap=.45)


def experiment(frame):
    fig = go.Figure()
    for (key, name), color in zip(EXPERIMENT.items(), COLORS.values()):
        fig.add_scatter(x=frame.time_min, y=frame[key], name=name, mode="lines+markers",
                        line_color=color, hovertemplate="%{x}분 · %{y} mL")
    return base(fig, 380).update_layout(xaxis_title="시간 (분)", yaxis_title="기체량 (mL)")


def heatmap(surface, bounds, food, stress):
    raw = surface["raw"]
    status = np.where(surface["outside"], "외삽", "관측 범위 안")
    custom = [[[float(raw[s, f]), str(status[s, f]), surface["gas"][f]]
               for f in range(21)] for s in range(11)]
    fig = go.Figure(go.Heatmap(
        z=surface["score"], x=list(range(21)), y=list(range(11)), customdata=custom,
        zmin=0, zmax=10, colorscale=["#eef7fa", "#a1e0d9", "#279b91", "#17558a", "#372d6c"],
        colorbar=dict(title="예상 점수", thickness=14, tickvals=[0, 2, 4, 6, 8, 10]),
        hovertemplate=("FODMAP %{x} · 스트레스 %{y}<br>예상 방귀 %{customdata[2]:.2f}회"
                       "<br>표시 %{z:.3f}점 · 원값 %{customdata[0]:.4f}<br>%{customdata[1]}<extra></extra>")))
    # Shade complete grid cells whose integer centers are outside the observed limits.
    left, right = np.ceil(bounds["fodmap"][0]) - .5, np.floor(bounds["fodmap"][1]) + .5
    bottom, top = np.ceil(bounds["stress"][0]) - .5, np.floor(bounds["stress"][1]) + .5
    left, right = max(-.5, left), min(20.5, right)
    shade = dict(fillcolor="rgba(246,248,251,.47)", line_width=0, layer="above")
    if left >= right or bottom >= top:
        fig.add_shape(type="rect", x0=-.5, x1=20.5, y0=-.5, y1=10.5, **shade)
    else:
        for x0, x1, y0, y1 in [(-.5, left, -.5, 10.5), (right, 20.5, -.5, 10.5),
                                (left, right, -.5, bottom), (left, right, top, 10.5)]:
            if x1 > x0 and y1 > y0:
                fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, **shade)
        fig.add_shape(type="rect", x0=left, x1=right, y0=bottom, y1=top,
                      line=dict(color=INK, width=2, dash="dot"))
    fig.add_scatter(x=[food], y=[stress], mode="markers", name="현재 입력", hoverinfo="skip",
                    marker=dict(size=13, color="#ffae35", line=dict(color="white", width=2)))
    base(fig, 440, False)
    fig.update_xaxes(title="FODMAP 총점", range=[-.5, 20.5], dtick=1)
    fig.update_yaxes(title="스트레스", range=[-.5, 10.5], dtick=1, showgrid=False)
    return fig


def scenario_line(values, axis, point, bounds, gas=False):
    units = "회" if gas else "점"
    label = "예상 방귀 횟수" if gas else "예상 복부팽만"
    fig = go.Figure()
    y = values if gas else np.clip(values, 0, 10)
    fig.add_scatter(x=list(range(len(values))), y=y, customdata=values,
                    mode="lines+markers", line_color=BLUE if gas else TEAL,
                    hovertemplate=axis + " %{x}<br>" + label + " %{y:.3f}" + units +
                    ("" if gas else "<br>원값 %{customdata:.4f}") + "<extra></extra>")
    for x0, x1 in [(0, min(bounds[0], len(values)-1)), (bounds[1], len(values)-1)]:
        if x0 < x1:
            fig.add_vrect(x0=x0, x1=x1, fillcolor="#dce4ed", opacity=.45, layer="below", line_width=0)
    fig.add_vline(x=point, line_color="#d18c13", line_dash="dot")
    base(fig, 290, False)
    fig.update_xaxes(title=axis, dtick=1 if len(values) == 11 else 2)
    fig.update_yaxes(title=f"{label} ({units})", rangemode="tozero")
    return fig


def _test_dates(folds):
    return folds.date.tolist() if "date" in folds else [f"Day {d}" for d in folds.day]


def predicted_path(folds, selected):
    fig = go.Figure()
    dates = _test_dates(folds)
    for field, label, color, dash in [("actual", "실측", INK, "solid"),
                                      ("predicted", f"Model {selected} 예측", COLORS[selected], "dash")]:
        fig.add_scatter(x=dates, y=folds[field], name=label, mode="lines+markers",
                        line=dict(color=color, dash=dash, width=2.5), marker_size=8,
                        customdata=folds.prediction_error,
                        hovertemplate="%{x} · %{y:.6f}점" + ("<br>오차 %{customdata:+.6f}" if field == "predicted" else ""))
    fig = base(fig, 315).update_layout(hovermode="x unified", yaxis_title="복부팽만 (점)")
    return fig.update_xaxes(type="category")


def error_path(details):
    fig = go.Figure()
    for model, folds in details.items():
        fig.add_bar(x=_test_dates(folds), y=folds.prediction_error, name="Model " + model,
                    marker_color=COLORS[model], hovertemplate="%{x} · %{y:+.6f}점")
    fig = base(fig, 310).update_layout(barmode="group", yaxis_title="실측 − 예측 (점)",
                                       hovermode="x unified")
    fig.update_xaxes(type="category")
    fig.update_yaxes(zeroline=True, zerolinecolor=INK)
    return fig


def daily_series(frame):
    fig = go.Figure()
    for column, name, color in [
        ("fodmap_total", "FODMAP", BLUE), ("flatulence", "방귀 횟수", "#cf8424"),
        ("bloating", "복부팽만", TEAL), ("stress", "스트레스", PURPLE), ("pain", "복통", "#c45669"),
    ]:
        unit = "회" if column == "flatulence" else "점"
        fig.add_scatter(x=frame.date.dt.strftime("%Y-%m-%d").tolist(), y=frame[column],
                        mode="lines+markers", name=name, line_color=color,
                        hovertemplate="%{y:.4~f}" + unit)
    base(fig, 345)
    fig.update_xaxes(type="date", tickformat="%m/%d", hoverformat="%Y-%m-%d")
    return fig.update_layout(hovermode="x unified", yaxis_title="점수 / 횟수", margin_t=72)
