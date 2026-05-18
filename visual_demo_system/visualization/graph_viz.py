from __future__ import annotations

import networkx as nx
import plotly.graph_objects as go


def build_graph_figure(graph: nx.Graph) -> go.Figure:
    if graph.number_of_nodes() == 0:
        return go.Figure()

    pos = nx.spring_layout(graph, seed=42, k=0.55)

    edge_x = []
    edge_y = []
    for src, dst in graph.edges():
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=0.8, color="#8ba3b8"),
        hoverinfo="none",
        name="Relations",
    )

    node_x = []
    node_y = []
    node_text = []
    node_color = []
    node_size = []

    for node_id, attrs in graph.nodes(data=True):
        x, y = pos[node_id]
        score = float(attrs.get("anomaly_score", 0.0))
        node_x.append(x)
        node_y.append(y)
        node_color.append(score)
        node_size.append(12 + 24 * min(score, 1.5))
        node_text.append(
            f"{attrs.get('label', node_id)}<br>"
            f"Node ID: {node_id}<br>"
            f"Anomaly Score: {score:.4f}<br>"
            f"Latest Value: {attrs.get('latest_value', 0.0):.4f}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers",
        hoverinfo="text",
        text=node_text,
        marker=dict(
            showscale=True,
            colorscale="YlOrRd",
            color=node_color,
            size=node_size,
            colorbar=dict(title="Anomaly"),
            line=dict(width=1.0, color="#22313f"),
        ),
        name="Risk Factors",
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title="当前时间窗口的风险因素图",
        showlegend=False,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
        plot_bgcolor="white",
    )
    return fig
