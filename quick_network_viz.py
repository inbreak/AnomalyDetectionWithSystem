# quick_network_viz.py
"""
快速网络可视化
"""
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# 使用您之前的处理结果
sample_window = processed_data['train'][0]
static_graph = processed_data['static_graph']

# 1. 快速绘制静态图
edge_index = static_graph['edge_index'].numpy()
edge_weights = static_graph['edge_weights'].numpy()

G_static = nx.Graph()
num_nodes = processed_data['num_features']

# 添加边
for i in range(edge_index.shape[1]):
    source, target = edge_index[0, i], edge_index[1, i]
    weight = edge_weights[i]
    G_static.add_edge(source, target, weight=weight)

# 绘制静态图
plt.figure(figsize=(12, 8))
pos = nx.spring_layout(G_static, k=2, iterations=50)
nx.draw(G_static, pos, node_size=100, node_color='lightblue',
        with_labels=True, font_size=8, alpha=0.7)
plt.title(f'ICAD数据集静态相关性网络\n节点数: {num_nodes}, 边数: {len(G_static.edges())}')
plt.savefig('icad_static_network.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"静态图已保存为 'icad_static_network.png'")
print(f"网络统计: 节点数={num_nodes}, 边数={len(G_static.edges())}")