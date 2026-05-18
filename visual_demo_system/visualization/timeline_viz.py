from __future__ import annotations

from typing import List

import plotly.graph_objects as go


def build_history_timeline(history_mean_scores: List[float], selected_index: int) -> go.Figure:
    xs = list(range(len(history_mean_scores)))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=history_mean_scores,
            mode="lines+markers",
            name="Historical Window Risk",
            line=dict(color="#1f77b4", width=3),
        )
    )
    if history_mean_scores:
        fig.add_vline(x=selected_index, line_dash="dash", line_color="#d62728")
    fig.update_layout(
        title="第三章历史窗口异常风险趋势",
        xaxis_title="Window Index",
        yaxis_title="Mean Node Anomaly Score",
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig
