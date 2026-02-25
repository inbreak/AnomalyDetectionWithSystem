import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import torch.nn.functional as F


@dataclass
class TemporalNode:
    """时序节点的数据结构"""
    variable_id: int  # 变量ID
    timestamp: float  # 时间戳
    node_type: str  # 节点类型
    features: torch.Tensor  # 节点特征


@dataclass
class TemporalEdge:
    """时序边的数据结构"""
    source: Tuple[int, float]  # (变量ID, 时间戳)
    target: Tuple[int, float]  # (变量ID, 时间戳)
    edge_type: str  # 边类型: 'self-temporal' 或 'neighbor-temporal'
    weight: float  # 边权重


class GraphConstructor(nn.Module):
    """时序异构演化图构建模块"""

    def __init__(self,
                 num_features: int,
                 num_node_types: int,
                 correlation_threshold: float = 0.3,
                 decay_lambda: float = 0.1,
                 temperature: float = 1.0,
                 static_weight_ratio: float = 0.5):
        """
        Args:
            num_features: 节点特征维度
            num_node_types: 节点类型数量
            correlation_threshold: 相关系数阈值
            decay_lambda: 时间衰减参数λ
            temperature: 温度参数γ
            static_weight_ratio: 静态权重比例g
        """
        super(GraphConstructor, self).__init__()

        self.num_features = num_features
        self.num_node_types = num_node_types
        self.correlation_threshold = correlation_threshold
        self.decay_lambda = decay_lambda
        self.temperature = temperature

        # 可学习的静态权重比例参数g
        self.static_weight_ratio = nn.Parameter(
            torch.tensor(static_weight_ratio), requires_grad=True
        )

        # 节点类型映射矩阵 (公式1中的Wm)
        self.node_type_mappings = nn.ModuleList([
            nn.Linear(num_features, num_features, bias=False)
            for _ in range(num_node_types)
        ])

        # 动态相似度计算的线性变换矩阵 (公式5中的WK和WQ)
        self.W_K = nn.Linear(num_features, num_features)
        self.W_Q = nn.Linear(num_features, num_features)

    def compute_static_topology(self,
                                multivariate_data: torch.Tensor) -> torch.Tensor:
        """
        计算静态拓扑结构

        Args:
            multivariate_data: 多变量时序数据 [num_variables, time_steps, features]

        Returns:
            static_weights: 静态权重矩阵 [num_variables, num_variables]
        """
        num_vars = multivariate_data.shape[0]

        # 计算变量间的相关系数
        correlation_matrix = torch.zeros(num_vars, num_vars)

        for i in range(num_vars):
            for j in range(num_vars):
                if i != j:
                    # 计算皮尔逊相关系数
                    xi = multivariate_data[i].flatten()
                    xj = multivariate_data[j].flatten()

                    correlation = torch.corrcoef(torch.stack([xi, xj]))[0, 1]
                    correlation_matrix[i, j] = correlation

        # 根据阈值构建邻接矩阵
        adjacency_matrix = (torch.abs(correlation_matrix) > self.correlation_threshold).float()

        # 使用相关系数的绝对值作为静态权重
        static_weights = torch.abs(correlation_matrix) * adjacency_matrix

        return static_weights

    def create_temporal_nodes(self,
                              data: torch.Tensor,
                              timestamps: List[float],
                              node_types: List[int]) -> Dict:
        """
        创建时序节点

        Args:
            data: 多变量时序数据 [num_variables, time_steps, features]
            timestamps: 时间戳列表
            node_types: 每个变量的节点类型

        Returns:
            temporal_nodes: 时序节点字典 {(var_id, timestamp): TemporalNode}
        """
        temporal_nodes = {}
        num_vars, num_timesteps, _ = data.shape

        for var_id in range(num_vars):
            for t_idx, timestamp in enumerate(timestamps):
                # 检查是否存在缺失值
                if not torch.isnan(data[var_id, t_idx]).any():
                    # 获取节点类型
                    node_type = node_types[var_id]

                    # 应用节点类型映射 (公式1)
                    node_features = self.node_type_mappings[node_type](data[var_id, t_idx])

                    # 创建时序节点
                    node = TemporalNode(
                        variable_id=var_id,
                        timestamp=timestamp,
                        node_type=str(node_type),
                        features=node_features
                    )

                    temporal_nodes[(var_id, timestamp)] = node

        return temporal_nodes

    def create_self_temporal_edges(self,
                                   temporal_nodes: Dict,
                                   timestamps: List[float]) -> List[TemporalEdge]:
        """
        创建自时序边 (公式2)

        Args:
            temporal_nodes: 时序节点字典
            timestamps: 排序后的时间戳列表

        Returns:
            self_temporal_edges: 自时序边列表
        """
        self_temporal_edges = []

        # 获取所有变量ID
        var_ids = set([node_key[0] for node_key in temporal_nodes.keys()])

        for var_id in var_ids:
            # 获取该变量的所有时间戳
            var_timestamps = sorted([
                t for (v, t) in temporal_nodes.keys() if v == var_id
            ])

            # 连接相邻时间点
            for i in range(len(var_timestamps) - 1):
                t_prev = var_timestamps[i]
                t_next = var_timestamps[i + 1]

                # 计算权重 (公式3)
                time_diff = t_next - t_prev
                weight = torch.exp(-self.decay_lambda * time_diff).item()

                edge = TemporalEdge(
                    source=(var_id, t_prev),
                    target=(var_id, t_next),
                    edge_type='self-temporal',
                    weight=weight
                )
                self_temporal_edges.append(edge)

        return self_temporal_edges

    def compute_dynamic_similarity(self,
                                   source_features: torch.Tensor,
                                   target_features: torch.Tensor) -> float:
        """
        计算方向敏感的动态相似度 (公式5)

        Args:
            source_features: 源节点特征
            target_features: 目标节点特征

        Returns:
            dynamic_weight: 动态权重
        """
        # 线性变换
        K = self.W_K(source_features)
        Q = self.W_Q(target_features)

        # 计算点积
        dot_product = torch.dot(K, Q)

        # 归一化
        norm_product = torch.norm(K) * torch.norm(Q)

        # 应用softplus激活函数
        dynamic_weight = F.softplus(
            self.temperature * (dot_product / (norm_product + 1e-8))
        )

        return dynamic_weight.item()

    def create_neighbor_temporal_edges(self,
                                       temporal_nodes: Dict,
                                       static_weights: torch.Tensor,
                                       timestamps: List[float]) -> List[TemporalEdge]:
        """
        创建邻居时序边 (公式4)

        Args:
            temporal_nodes: 时序节点字典
            static_weights: 静态权重矩阵
            timestamps: 排序后的时间戳列表

        Returns:
            neighbor_temporal_edges: 邻居时序边列表
        """
        neighbor_temporal_edges = []
        num_vars = static_weights.shape[0]

        # 对每对在静态图中连接的变量
        for i in range(num_vars):
            for j in range(num_vars):
                if static_weights[i, j] > 0 and i != j:
                    # 获取两个变量的时间戳
                    var_i_timestamps = sorted([
                        t for (v, t) in temporal_nodes.keys() if v == i
                    ])
                    var_j_timestamps = sorted([
                        t for (v, t) in temporal_nodes.keys() if v == j
                    ])

                    # 找到相邻时间点并创建边
                    for t_idx in range(len(timestamps) - 1):
                        t_prev = timestamps[t_idx]
                        t_next = timestamps[t_idx + 1]

                        # 检查节点是否存在
                        if (t_prev in var_j_timestamps and
                                t_next in var_i_timestamps and
                                (j, t_prev) in temporal_nodes and
                                (i, t_next) in temporal_nodes):
                            # 获取节点特征
                            source_node = temporal_nodes[(j, t_prev)]
                            target_node = temporal_nodes[(i, t_next)]

                            # 计算动态权重 (公式5)
                            dynamic_weight = self.compute_dynamic_similarity(
                                source_node.features, target_node.features
                            )

                            # 计算最终权重 (公式6)
                            time_diff = t_next - t_prev
                            decay_factor = torch.exp(-self.decay_lambda * time_diff).item()

                            final_weight = (
                                                   self.static_weight_ratio * static_weights[j, i].item() +
                                                   (1 - self.static_weight_ratio) * dynamic_weight
                                           ) * decay_factor

                            edge = TemporalEdge(
                                source=(j, t_prev),
                                target=(i, t_next),
                                edge_type='neighbor-temporal',
                                weight=final_weight
                            )
                            neighbor_temporal_edges.append(edge)

        return neighbor_temporal_edges

    def construct_temporal_heterogeneous_graph(self,
                                               multivariate_data: torch.Tensor,
                                               timestamps: List[float],
                                               node_types: List[int]) -> Dict:
        """
        构建完整的时序异构演化图

        Args:
            multivariate_data: 多变量时序数据 [num_variables, time_steps, features]
            timestamps: 时间戳列表
            node_types: 每个变量的节点类型

        Returns:
            graph_dict: 包含节点和边信息的字典
        """
        # 1. 计算静态拓扑结构
        static_weights = self.compute_static_topology(multivariate_data)

        # 2. 创建时序节点
        temporal_nodes = self.create_temporal_nodes(
            multivariate_data, timestamps, node_types
        )

        # 3. 创建自时序边
        self_temporal_edges = self.create_self_temporal_edges(
            temporal_nodes, sorted(timestamps)
        )

        # 4. 创建邻居时序边
        neighbor_temporal_edges = self.create_neighbor_temporal_edges(
            temporal_nodes, static_weights, sorted(timestamps)
        )

        # 5. 构建图数据结构
        graph_dict = {
            'nodes': temporal_nodes,
            'self_temporal_edges': self_temporal_edges,
            'neighbor_temporal_edges': neighbor_temporal_edges,
            'static_weights': static_weights,
            'timestamps': sorted(timestamps),
            'num_node_types': self.num_node_types
        }

        return graph_dict

    def forward(self,
                multivariate_data: torch.Tensor,
                timestamps: List[float],
                node_types: List[int]) -> Dict:
        """
        前向传播

        Args:
            multivariate_data: 多变量时序数据
            timestamps: 时间戳列表
            node_types: 节点类型列表

        Returns:
            temporal_heterogeneous_graph: 时序异构演化图
        """
        return self.construct_temporal_heterogeneous_graph(
            multivariate_data, timestamps, node_types
        )