# utils/visualizations.py
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from typing import Dict, List
import torch


def plot_temporal_graph_structure(temporal_graph: Dict,
                                  max_nodes: int = 50,
                                  save_path: str = None):
    """
    可视化时序异构图的结构

    Args:
        temporal_graph: 时序异构图字典
        max_nodes: 最大显示节点数
        save_path: 保存路径
    """
    # 创建NetworkX图
    G = nx.DiGraph()

    # 添加节点
    nodes = temporal_graph['nodes']
    node_list = list(nodes.keys())[:max_nodes]

    for node_key in node_list:
        node = nodes[node_key]
        var_id, timestamp = node_key
        G.add_node(node_key,
                   var_id=var_id,
                   timestamp=timestamp,
                   node_type=node.node_type)

    # 添加边
    for edge in temporal_graph['self_temporal_edges']:
        if edge.source in node_list and edge.target in node_list:
            G.add_edge(edge.source, edge.target,
                       weight=edge.weight,
                       edge_type='self-temporal')

    for edge in temporal_graph['neighbor_temporal_edges']:
        if edge.source in node_list and edge.target in node_list:
            G.add_edge(edge.source, edge.target,
                       weight=edge.weight,
                       edge_type='neighbor-temporal')

    # 创建布局
    pos = {}
    timestamps = sorted(set([t for _, t in node_list]))
    var_ids = sorted(set([v for v, _ in node_list]))

    # 时间为x轴，变量ID为y轴
    for i, t in enumerate(timestamps):
        for j, v in enumerate(var_ids):
            if (v, t) in node_list:
                pos[(v, t)] = (i, j)

    # 绘图
    plt.figure(figsize=(15, 10))

    # 绘制节点
    node_colors = []
    for node in G.nodes():
        node_type = G.nodes[node]['node_type']
        if node_type == '0':
            node_colors.append('lightblue')
        else:
            node_colors.append('lightcoral')

    nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                           node_size=300, alpha=0.9)

    # 绘制边
    self_edges = [(u, v) for u, v, d in G.edges(data=True)
                  if d['edge_type'] == 'self-temporal']
    neighbor_edges = [(u, v) for u, v, d in G.edges(data=True)
                      if d['edge_type'] == 'neighbor-temporal']

    nx.draw_networkx_edges(G, pos, edgelist=self_edges,
                           edge_color='blue', alpha=0.5,
                           width=2, arrows=True)
    nx.draw_networkx_edges(G, pos, edgelist=neighbor_edges,
                           edge_color='red', alpha=0.3,
                           width=1, arrows=True)

    plt.title('Temporal Heterogeneous Graph Structure', fontsize=16)
    plt.xlabel('Time Steps', fontsize=12)
    plt.ylabel('Variable ID', fontsize=12)
    plt.grid(True, alpha=0.3)

    # 添加图例
    blue_patch = plt.Line2D([0], [0], color='blue', linewidth=2,
                            label='Self-temporal edges')
    red_patch = plt.Line2D([0], [0], color='red', linewidth=2,
                           label='Neighbor-temporal edges')
    plt.legend(handles=[blue_patch, red_patch])

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_feature_importance(feature_names: List[str],
                            importance_scores: np.ndarray,
                            top_k: int = 20,
                            save_path: str = None):
    """
    绘制特征重要性图

    Args:
        feature_names: 特征名称列表
        importance_scores: 重要性分数
        top_k: 显示前k个最重要的特征
        save_path: 保存路径
    """
    # 获取top_k个最重要的特征
    indices = np.argsort(importance_scores)[-top_k:]
    top_features = [feature_names[i] for i in indices]
    top_scores = importance_scores[indices]

    # 绘图
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(top_features)), top_scores)
    plt.yticks(range(len(top_features)), top_features)
    plt.xlabel('Importance Score')
    plt.title(f'Top {top_k} Most Important Features')
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()