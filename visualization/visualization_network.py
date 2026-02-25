# visualization_network.py
"""
网络图可视化模块
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


class NetworkVisualizer:
    """
    网络图可视化器
    """

    def __init__(self, figsize=(12, 8)):
        self.figsize = figsize
        plt.style.use('seaborn-v0_8')

    def extract_window_graph(self, window_data: Dict, time_step: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        从时间窗口中提取指定时间步的图结构

        Args:
            window_data: 时间窗口数据
            time_step: 要可视化的时间步 (0 到 look_window-1)

        Returns:
            adj_matrix: 邻接矩阵
            node_features: 节点特征
            node_positions: 节点位置
        """
        edge_index = window_data['edge_index']  # [2, num_edges]
        edge_weights = window_data['edge_weights']  # [num_edges]
        edge_types = window_data['edge_types']  # [num_edges]
        node_features = window_data['node_features']  # [time_steps, num_nodes]

        time_steps, num_nodes = node_features.shape

        # 计算每个时间步的节点偏移
        node_offset = time_step * num_nodes

        # 筛选出当前时间步相关的边
        mask = ((edge_index[0] >= node_offset) & (edge_index[0] < node_offset + num_nodes) &
                (edge_index[1] >= node_offset) & (edge_index[1] < node_offset + num_nodes))

        current_edges = edge_index[:, mask]
        current_weights = edge_weights[mask]
        current_types = edge_types[mask]

        # 转换为相对节点索引
        current_edges = current_edges - node_offset

        # 构建邻接矩阵
        adj_matrix = np.zeros((num_nodes, num_nodes))
        if current_edges.shape[1] > 0:
            adj_matrix[current_edges[0], current_edges[1]] = current_weights.numpy()

        return adj_matrix, node_features[time_step].numpy(), current_types.numpy()

    def plot_static_graph(self, processed_data: Dict, feature_names: Optional[List[str]] = None,
                          save_path: Optional[str] = None) -> None:
        """
        绘制静态图结构
        """
        static_graph = processed_data['static_graph']
        edge_index = static_graph['edge_index'].numpy()
        edge_weights = static_graph['edge_weights'].numpy()
        num_features = processed_data['num_features']

        # 创建NetworkX图
        G = nx.Graph()

        # 添加节点
        for i in range(num_features):
            G.add_node(i)

        # 添加边
        for i in range(edge_index.shape[1]):
            source, target = edge_index[0, i], edge_index[1, i]
            weight = edge_weights[i]
            G.add_edge(source, target, weight=weight)

        # 设置布局
        pos = nx.spring_layout(G, k=3, iterations=50, seed=42)

        # 绘制图
        plt.figure(figsize=self.figsize)

        # 绘制边
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        nx.draw_networkx_edges(G, pos, alpha=0.6, width=[w * 3 for w in weights],
                               edge_color=weights, edge_cmap=plt.cm.Blues)

        # 绘制节点
        node_colors = range(len(G.nodes()))
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=300,
                               cmap=plt.cm.Set3, alpha=0.8)

        # 添加标签
        if feature_names and len(feature_names) == num_features:
            labels = {i: feature_names[i][:8] for i in range(num_features)}  # 截断长标签
        else:
            labels = {i: f'F{i}' for i in range(num_features)}

        nx.draw_networkx_labels(G, pos, labels, font_size=8)

        plt.title(f'静态图结构 (节点数: {num_features}, 边数: {len(edges)})', fontsize=14)
        plt.axis('off')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        print(f"静态图统计:")
        print(f"  节点数: {len(G.nodes())}")
        print(f"  边数: {len(G.edges())}")
        print(f"  平均度: {2 * len(G.edges()) / len(G.nodes()):.2f}")
        print(f"  连通分量: {nx.number_connected_components(G)}")

    def plot_temporal_graph(self, window_data: Dict, time_step: int = 0,
                            feature_names: Optional[List[str]] = None,
                            save_path: Optional[str] = None) -> None:
        """
        绘制指定时间步的时间图
        """
        adj_matrix, node_features, edge_types = self.extract_window_graph(window_data, time_step)
        num_nodes = len(node_features)

        # 创建NetworkX图
        G = nx.Graph()

        # 添加节点和边
        for i in range(num_nodes):
            G.add_node(i, feature_value=node_features[i])

        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                if adj_matrix[i, j] > 0:
                    G.add_edge(i, j, weight=adj_matrix[i, j])

        if len(G.edges()) == 0:
            print(f"警告: 时间步 {time_step} 没有边连接，可能需要调整相关性阈值")
            return

        # 设置布局
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

        # 绘制图
        plt.figure(figsize=self.figsize)

        # 绘制边
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        nx.draw_networkx_edges(G, pos, alpha=0.6, width=[w * 2 for w in weights],
                               edge_color=weights, edge_cmap=plt.cm.Reds)

        # 根据节点特征值设置颜色
        node_values = [G.nodes[node]['feature_value'] for node in G.nodes()]
        nodes = nx.draw_networkx_nodes(G, pos, node_color=node_values,
                                       node_size=400, cmap=plt.cm.RdYlBu, alpha=0.8)

        # 添加颜色条
        plt.colorbar(nodes, label='节点特征值')

        # 添加标签
        if feature_names and len(feature_names) == num_nodes:
            labels = {i: feature_names[i][:6] for i in range(num_nodes)}
        else:
            labels = {i: f'N{i}' for i in range(num_nodes)}

        nx.draw_networkx_labels(G, pos, labels, font_size=6)

        plt.title(f'时间步 {time_step} 的网络图 (节点数: {num_nodes}, 边数: {len(edges)})', fontsize=14)
        plt.axis('off')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        print(f"时间步 {time_step} 图统计:")
        print(f"  节点数: {len(G.nodes())}")
        print(f"  边数: {len(G.edges())}")
        print(f"  节点特征值范围: [{min(node_values):.3f}, {max(node_values):.3f}]")

    def plot_temporal_evolution(self, window_data: Dict, time_steps: List[int] = [0, 5, 10, 15],
                                feature_names: Optional[List[str]] = None,
                                save_path: Optional[str] = None) -> None:
        """
        绘制多个时间步的网络演化
        """
        num_plots = len(time_steps)
        cols = 2
        rows = (num_plots + 1) // 2

        fig, axes = plt.subplots(rows, cols, figsize=(self.figsize[0] * cols, self.figsize[1] * rows))
        if num_plots == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes.reshape(1, -1)

        for idx, time_step in enumerate(time_steps):
            row = idx // cols
            col = idx % cols
            ax = axes[row, col] if rows > 1 else axes[col]

            adj_matrix, node_features, _ = self.extract_window_graph(window_data, time_step)
            num_nodes = len(node_features)

            # 创建子图的NetworkX图
            G = nx.Graph()
            for i in range(num_nodes):
                G.add_node(i, feature_value=node_features[i])

            for i in range(num_nodes):
                for j in range(i + 1, num_nodes):
                    if adj_matrix[i, j] > 0:
                        G.add_edge(i, j, weight=adj_matrix[i, j])

            if len(G.edges()) > 0:
                pos = nx.spring_layout(G, k=1.5, iterations=30, seed=42)

                # 绘制边
                edges = G.edges()
                weights = [G[u][v]['weight'] for u, v in edges]
                nx.draw_networkx_edges(G, pos, alpha=0.5, width=[w * 1.5 for w in weights],
                                       edge_color='gray', ax=ax)

                # 绘制节点
                node_values = [G.nodes[node]['feature_value'] for node in G.nodes()]
                nodes = nx.draw_networkx_nodes(G, pos, node_color=node_values,
                                               node_size=200, cmap=plt.cm.RdYlBu,
                                               alpha=0.8, ax=ax)

                # 添加简化标签
                if num_nodes <= 20:  # 只在节点数较少时显示标签
                    labels = {i: f'{i}' for i in range(num_nodes)}
                    nx.draw_networkx_labels(G, pos, labels, font_size=6, ax=ax)

            ax.set_title(f'时间步 {time_step}', fontsize=12)
            ax.axis('off')

        # 隐藏多余的子图
        for idx in range(num_plots, rows * cols):
            row = idx // cols
            col = idx % cols
            if rows > 1:
                axes[row, col].axis('off')
            else:
                axes[col].axis('off')

        plt.suptitle('时间网络演化', fontsize=16)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_interactive_network(self, window_data: Dict, time_step: int = 0,
                                 feature_names: Optional[List[str]] = None) -> None:
        """
        创建交互式网络图 (使用Plotly)
        """
        adj_matrix, node_features, edge_types = self.extract_window_graph(window_data, time_step)
        num_nodes = len(node_features)

        # 创建NetworkX图
        G = nx.Graph()
        for i in range(num_nodes):
            G.add_node(i, feature_value=node_features[i])

        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                if adj_matrix[i, j] > 0:
                    G.add_edge(i, j, weight=adj_matrix[i, j])

        if len(G.edges()) == 0:
            print("没有边可显示")
            return

        # 设置布局
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

        # 准备边数据
        edge_x = []
        edge_y = []
        edge_info = []

        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            weight = G[edge[0]][edge[1]]['weight']
            edge_info.append(f'节点 {edge[0]} - 节点 {edge[1]}<br>权重: {weight:.3f}')

        # 创建边的trace
        edge_trace = go.Scatter(x=edge_x, y=edge_y,
                                line=dict(width=0.5, color='#888'),
                                hoverinfo='none',
                                mode='lines')

        # 准备节点数据
        node_x = []
        node_y = []
        node_text = []
        node_color = []

        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)

            # 节点信息
            feature_val = G.nodes[node]['feature_value']
            adjacencies = list(G.neighbors(node))

            if feature_names and len(feature_names) > node:
                node_name = feature_names[node]
            else:
                node_name = f'节点 {node}'

            node_text.append(f'{node_name}<br>'
                             f'特征值: {feature_val:.3f}<br>'
                             f'连接数: {len(adjacencies)}<br>'
                             f'邻居: {adjacencies[:5]}')  # 只显示前5个邻居

            node_color.append(feature_val)

        # 创建节点的trace
        node_trace = go.Scatter(x=node_x, y=node_y,
                                mode='markers',
                                hoverinfo='text',
                                text=node_text,
                                marker=dict(showscale=True,
                                            colorscale='RdYlBu',
                                            reversescale=True,
                                            color=node_color,
                                            size=15,
                                            colorbar=dict(thickness=15,
                                                          xanchor="left",
                                                          titleside="right",
                                                          title="节点特征值")))

        # 创建图形
        fig = go.Figure(data=[edge_trace, node_trace],
                        layout=go.Layout(
                            title=f'交互式网络图 - 时间步 {time_step}',
                            titlefont_size=16,
                            showlegend=False,
                            hovermode='closest',
                            margin=dict(b=20, l=5, r=5, t=40),
                            annotations=[dict(
                                text="点击节点查看详细信息",
                                showarrow=False,
                                xref="paper", yref="paper",
                                x=0.005, y=-0.002,
                                xanchor='left', yanchor='bottom',
                                font=dict(color="black", size=12)
                            )],
                            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)))

        fig.show()


# 使用示例
def visualize_network_example():
    """
    网络可视化使用示例
    """
    # 假设您已经有了processed_data
    from data.data_loader import THeGraLDataLoader
    from data.preprocessor import THeGraLDataProcessor

    # 重新加载数据
    config = {
        'look_window': 20,
        'stride_window': 1,
        'missing_rate': 0.0,  # 为了可视化清晰，暂时不添加缺失值
        'correlation_threshold': 0.3,  # 降低阈值以获得更多连接
        'normalization_method': 'standard',
        'decay_param': 1.0,
        'data_dir': './data/datasets'
    }

    loader = THeGraLDataLoader(config)
    processor = THeGraLDataProcessor(config)

    # 加载ICAD数据
    raw_data = loader.load_dataset('ICAD', file_path='../data/datasets/icad/dataSet.csv')
    processed_data = processor.process_complete_pipeline(raw_data)

    # 创建可视化器
    visualizer = NetworkVisualizer(figsize=(15, 10))

    # 生成特征名称（如果有的话）
    feature_names = [f'特征_{i}' for i in range(processed_data['num_features'])]

    print("=== 开始网络可视化 ===")

    # 1. 绘制静态图
    print("\n1. 绘制静态图结构...")
    visualizer.plot_static_graph(processed_data, feature_names,
                                 save_path='static_network.png')

    # 2. 选择第一个训练窗口进行可视化
    if processed_data['train']:
        sample_window = processed_data['train'][0]

        # 3. 绘制特定时间步的网络
        print("\n2. 绘制时间步 0 的网络...")
        visualizer.plot_temporal_graph(sample_window, time_step=0,
                                       feature_names=feature_names,
                                       save_path='temporal_network_t0.png')

        # 4. 绘制时间演化
        print("\n3. 绘制时间网络演化...")
        time_steps = [0, 5, 10, 15] if sample_window['node_features'].shape[0] > 15 else [0, 2, 4, 6]
        visualizer.plot_temporal_evolution(sample_window, time_steps,
                                           feature_names,
                                           save_path='network_evolution.png')

        # 5. 创建交互式网络图
        print("\n4. 创建交互式网络图...")
        try:
            visualizer.plot_interactive_network(sample_window, time_step=0,
                                                feature_names=feature_names)
        except Exception as e:
            print(f"交互式图形创建失败: {e}")
            print("请确保安装了plotly: pip install plotly")

    print("\n=== 网络可视化完成 ===")


if __name__ == "__main__":
    visualize_network_example()