from __future__ import annotations

from typing import Dict, List

import networkx as nx
import torch


def build_window_graph(
    window: Dict,
    feature_names: List[str],
    node_scores: torch.Tensor,
    max_edges: int = 220,
    focus_topk: int = 12,
) -> nx.Graph:
    """Create a compact visualization graph for the current time window."""
    graph = nx.Graph()
    node_scores = node_scores.detach().cpu().float()
    latest_values = window["node_features"][-1].detach().cpu().float()
    top_nodes = set(torch.topk(node_scores, k=min(focus_topk, node_scores.numel())).indices.tolist())

    for node_id in range(node_scores.numel()):
        graph.add_node(
            int(node_id),
            label=feature_names[node_id] if node_id < len(feature_names) else f"Factor {node_id}",
            anomaly_score=float(node_scores[node_id].item()),
            latest_value=float(latest_values[node_id].item()),
            is_top=node_id in top_nodes,
        )

    edge_index = window.get("edge_index")
    edge_weights = window.get("edge_weights")
    edge_types = window.get("edge_types")
    if edge_index is None or edge_weights is None:
        return graph

    candidates = []
    num_edges = int(edge_index.shape[1])
    for idx in range(num_edges):
        src = int(edge_index[0, idx].item())
        dst = int(edge_index[1, idx].item())
        if src == dst:
            continue
        weight = float(edge_weights[idx].item())
        edge_type = int(edge_types[idx].item()) if edge_types is not None else 0
        focus_bonus = 1.0 if (src in top_nodes or dst in top_nodes) else 0.0
        score = abs(weight) + focus_bonus
        candidates.append((score, src, dst, weight, edge_type))

    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, src, dst, weight, edge_type in candidates[:max_edges]:
        graph.add_edge(src, dst, weight=weight, edge_type=edge_type)

    return graph
