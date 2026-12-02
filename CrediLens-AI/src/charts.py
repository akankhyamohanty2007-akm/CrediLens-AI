"""Plotly figures with a shared dark fintech style."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src import config

P = config.PALETTE
FONT = "Manrope, 'Segoe UI', system-ui, sans-serif"


def _style(fig: go.Figure, height: int = 340, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=margin or dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=P["text"], size=13),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=P["panel"], font_color=P["text"], bordercolor=P["line"]),
    )
    fig.update_xaxes(gridcolor=P["line"], zerolinecolor=P["line"], linecolor=P["line"])
    fig.update_yaxes(gridcolor=P["line"], zerolinecolor=P["line"], linecolor=P["line"])
    return fig


def risk_gauge(probability: float, low: float, high: float, category: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number=dict(suffix="%", valueformat=".1f", font=dict(size=46, color=P["text"])),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor=P["muted"], tickfont=dict(color=P["muted"])),
                bar=dict(color=config.RISK_COLORS[category], thickness=0.28),
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
                steps=[
                    dict(range=[0, low * 100], color="rgba(79,209,165,0.22)"),
                    dict(range=[low * 100, high * 100], color="rgba(227,181,91,0.22)"),
                    dict(range=[high * 100, 100], color="rgba(255,107,107,0.22)"),
                ],
            ),
        )
    )
    return _style(fig, height=250, margin=dict(l=20, r=20, t=20, b=0))


def contribution_bar(df: pd.DataFrame, unit: str, top_n: int = 8) -> go.Figure:
    top = df.head(top_n).iloc[::-1]
    colors = [P["high"] if c > 0 else P["low"] for c in top["contribution"]]
    fig = go.Figure(
        go.Bar(
            x=top["contribution"],
            y=top["label"],
            orientation="h",
            marker_color=colors,
            customdata=np.stack([top["value"], top["effect"]], axis=-1),
            hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br>%{customdata[1]}: %{x:+.3f}<extra></extra>",
        )
    )
    fig.update_xaxes(title=f"Effect on predicted risk ({unit}); right = raises risk")
    fig.update_yaxes(showgrid=False)
    return _style(fig, height=max(260, 38 * len(top) + 70))


def importance_bar(df: pd.DataFrame, x_title: str, top_n: int = 12) -> go.Figure:
    top = df.head(top_n).iloc[::-1]
    fig = go.Figure(
        go.Bar(x=top["importance"], y=top["label"], orientation="h", marker_color=P["ice"],
               hovertemplate="<b>%{y}</b><br>%{x:.3f}<extra></extra>")
    )
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(showgrid=False)
    return _style(fig, height=max(280, 34 * len(top) + 70))


def confusion_matrix_fig(tn: int, fp: int, fn: int, tp: int) -> go.Figure:
    z = [[tn, fp], [fn, tp]]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Predicted low risk", "Predicted high risk"],
            y=["Actually repaid", "Actually defaulted"],
            colorscale=[[0, P["panel"]], [1, P["ice"]]],
            showscale=False,
            text=[[f"{v:,}" for v in row] for row in z],
            texttemplate="%{text}",
            textfont=dict(size=20, color=P["text"]),
            hovertemplate="%{y} / %{x}: %{z:,}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return _style(fig, height=300)


def roc_fig(fpr, tpr, auc: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                             line=dict(color=P["muted"], dash="dash")))
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC {auc:.3f})",
                             line=dict(color=P["gold"], width=3)))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate (recall)", range=[0, 1.02])
    fig.update_layout(legend=dict(x=0.55, y=0.08))
    return _style(fig, height=320)


def sweep_fig(sweep: pd.DataFrame, current: float) -> go.Figure:
    fig = go.Figure()
    for col, color, name in (("recall", P["high"], "Recall"), ("precision", P["ice"], "Precision"), ("f1", P["gold"], "F1")):
        fig.add_trace(go.Scatter(x=sweep["threshold"], y=sweep[col], mode="lines+markers", name=name,
                                 line=dict(color=color, width=2.5), marker=dict(size=5)))
    fig.add_vline(x=current, line_dash="dot", line_color=P["muted"],
                  annotation_text="current high-risk threshold", annotation_font_color=P["muted"])
    fig.update_xaxes(title="High-risk probability threshold", range=[0, 1])
    fig.update_yaxes(title="Score (high-risk class)", range=[0, 1.02])
    return _style(fig, height=320)


def probability_hist(probs, low: float, high: float, title: str | None = None) -> go.Figure:
    fig = go.Figure(go.Histogram(x=np.asarray(probs) * 100, xbins=dict(start=0, end=100, size=5),
                                 marker_color=P["ice"], marker_line_color=P["ink"], marker_line_width=1))
    fig.add_vrect(x0=0, x1=low * 100, fillcolor=P["low"], opacity=0.10, line_width=0)
    fig.add_vrect(x0=low * 100, x1=high * 100, fillcolor=P["moderate"], opacity=0.10, line_width=0)
    fig.add_vrect(x0=high * 100, x1=100, fillcolor=P["high"], opacity=0.10, line_width=0)
    fig.update_xaxes(title="Predicted default probability (%)", range=[0, 100])
    fig.update_yaxes(title="Applicants")
    fig.update_layout(bargap=0.05, title=dict(text=title or "", font=dict(size=14)))
    return _style(fig, height=300)


def category_bar(counts: dict[str, int]) -> go.Figure:
    cats = [config.RISK_LOW, config.RISK_MODERATE, config.RISK_HIGH]
    fig = go.Figure(
        go.Bar(x=cats, y=[counts.get(c, 0) for c in cats], marker_color=[config.RISK_COLORS[c] for c in cats],
               hovertemplate="%{x}: %{y}<extra></extra>")
    )
    fig.update_yaxes(title="Assessments", dtick=1, rangemode="tozero")
    fig.update_xaxes(showgrid=False)
    return _style(fig, height=300)
