from __future__ import annotations

from typing import List

import plotly.graph_objects as go


def build_score_bar(top_nodes: List[dict], threshold: float) -> go.Figure:
    names = [item["node_name"] for item in top_nodes]
    scores = [item["score"] for item in top_nodes]
    colors = ["#d62728" if item["is_anomalous"] else "#1f77b4" for item in top_nodes]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=scores, marker_color=colors, name="Node Score"))
    fig.add_hline(y=threshold, line_dash="dash", line_color="#2ca02c", annotation_text=f"Threshold={threshold:.4f}")
    fig.update_layout(
        title="Top-K 异常节点分数",
        xaxis_title="Node",
        yaxis_title="Anomaly Score",
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig
