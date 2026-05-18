from __future__ import annotations

from typing import List

import plotly.graph_objects as go


def build_prediction_figure(history_scores: List[float], future_scores: List[float]) -> go.Figure:
    hist_x = list(range(len(history_scores)))
    fut_x = list(range(len(history_scores), len(history_scores) + len(future_scores)))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_x,
            y=history_scores,
            mode="lines+markers",
            name="Historical Risk",
            line=dict(color="#1f77b4", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fut_x,
            y=future_scores,
            mode="lines+markers",
            name="Predicted Risk",
            line=dict(color="#ff7f0e", width=3, dash="dash"),
        )
    )
    fig.update_layout(
        title="第四章异常演化预测趋势",
        xaxis_title="Window Index",
        yaxis_title="Mean Risk Score",
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig
