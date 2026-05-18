"""
数据预处理器 - 负责数据清洗、转换和图结构构建（增强版）
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import mutual_info_regression
from typing import Dict, List, Tuple, Optional
import warnings
import networkx as nx

class THeGraLDataProcessor:
    """
    THeGraL-AD数据预处理器（增强版）
    """

    def __init__(self, config: Dict):
        self.config = config
        self.look_window = config.get('look_window', 20)
        self.stride_window = config.get('stride_window', 1)
        self.missing_rate = config.get('missing_rate', 0.0)
        self.missing_type = config.get('missing_type', 'random_point')
        self.missing_seed = config.get('missing_seed', 56789)
        self.missing_fill_strategy = config.get('missing_fill_strategy', 'zero')
        self.correlation_threshold = config.get('correlation_threshold', 0.5)
        self.normalization_method = config.get('normalization_method', 'standard')
        self.decay_param = config.get('decay_param', 1.0)

        # 新增配置参数
        self.target_connectivity = config.get('target_connectivity', 0.08)  # 目标连通性
        self.use_multilevel_graph = config.get('use_multilevel_graph', False)  # 多层次图
        self.use_causal_edges = config.get('use_causal_edges', False)  # 因果边
        self.use_adaptive_threshold = config.get('use_adaptive_threshold', True)  # 自适应阈值

        # 参数验证
        if self.look_window <= 0:
            raise ValueError("look_window must be positive")
        if self.stride_window <= 0:
            raise ValueError("stride_window must be positive")
        if not 0 <= self.missing_rate < 1:
            raise ValueError("missing_rate must be in [0, 1)")
        if self.missing_type not in {'random_point', 'random'}:
            raise ValueError(
                f"Unsupported missing_type: {self.missing_type}. "
                f"Only the thesis-aligned random point dropping is supported."
            )
        if not 0 <= self.correlation_threshold <= 1:
            raise ValueError("correlation_threshold must be in [0, 1]")
        if not 0 <= self.target_connectivity <= 1:
            raise ValueError("target_connectivity must be in [0, 1]")

        # 初始化标准化器
        if self.normalization_method == 'standard':
            self.scaler = StandardScaler()
        elif self.normalization_method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unsupported normalization method: {self.normalization_method}")

    def normalize_data(self, train_data: np.ndarray,
                       test_data: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """数据标准化"""
        if train_data.size == 0:
            raise ValueError("Training data is empty")

        # 处理NaN值
        train_data_clean = self._handle_nan_for_fitting(train_data)

        # 在训练数据上拟合scaler
        try:
            normalized_train = self.scaler.fit_transform(train_data_clean)
        except Exception as e:
            raise ValueError(f"Error during normalization: {e}")

        # 恢复原始NaN位置
        nan_mask = np.isnan(train_data)
        normalized_train[nan_mask] = np.nan

        if test_data is not None:
            # 处理测试数据中的NaN
            test_data_clean = self._handle_nan_for_transform(test_data)
            normalized_test = self.scaler.transform(test_data_clean)

            # 恢复原始NaN位置
            test_nan_mask = np.isnan(test_data)
            normalized_test[test_nan_mask] = np.nan

            return normalized_train, normalized_test

        return normalized_train, None

    def _handle_nan_for_fitting(self, data: np.ndarray) -> np.ndarray:
        """处理NaN值用于scaler拟合"""
        data_clean = data.copy()
        for col in range(data.shape[1]):
            col_data = data[:, col]
            if np.isnan(col_data).any():
                if np.isnan(col_data).all():
                    warnings.warn(f"Column {col} contains all NaN values, filling with 0")
                    col_data[:] = 0
                else:
                    col_mean = np.nanmean(col_data)
                    col_data[np.isnan(col_data)] = col_mean
                data_clean[:, col] = col_data
        return data_clean

    def _handle_nan_for_transform(self, data: np.ndarray) -> np.ndarray:
        """处理NaN值用于scaler变换"""
        data_clean = data.copy()
        for col in range(data.shape[1]):
            col_data = data[:, col]
            if np.isnan(col_data).any():
                if hasattr(self.scaler, 'mean_'):
                    fill_value = self.scaler.mean_[col]
                else:
                    fill_value = 0
                col_data[np.isnan(col_data)] = fill_value
                data_clean[:, col] = col_data
        return data_clean

    def _build_causal_graph(self, data: np.ndarray) -> np.ndarray:
        """基于工业链领域知识构建因果图"""
        num_features = data.shape[1]
        causal_adj = np.zeros((num_features, num_features))

        # 根据ICAD数据集的特征类型定义因果关系
        # 成本指标 -> 效率指标 -> 满意度指标
        cost_features = list(range(0, min(10, num_features)))  # 前10个作为成本相关
        efficiency_features = list(range(10, min(30, num_features)))  # 中间20个作为效率相关
        satisfaction_features = list(range(30, min(50, num_features)))  # 后面的作为满意度相关

        # 添加因果边：成本 -> 效率
        for cost_idx in cost_features:
            for eff_idx in efficiency_features:
                if cost_idx < num_features and eff_idx < num_features:
                    causal_adj[cost_idx, eff_idx] = 1

        # 添加因果边：效率 -> 满意度
        for eff_idx in efficiency_features:
            for sat_idx in satisfaction_features:
                if eff_idx < num_features and sat_idx < num_features:
                    causal_adj[eff_idx, sat_idx] = 1

        return causal_adj

    def build_adaptive_static_graph(self, data: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        优化的自适应图构建 - 提高效率和准确性
        """
        data_clean = self._handle_nan_for_fitting(data)
        n_features = data_clean.shape[1]
        
        # 计算相关系数矩阵
        correlation_matrix = np.corrcoef(data_clean.T)
        correlation_matrix = np.nan_to_num(correlation_matrix, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 获取上三角相关系数
        abs_corr = np.abs(correlation_matrix)
        upper_triangle_indices = np.triu_indices_from(abs_corr, k=1)
        all_correlations = abs_corr[upper_triangle_indices]
        
        # 智能目标边数计算
        target_edges = self._calculate_optimal_edge_count(n_features, all_correlations)
        
        print(f"🔗 Graph construction for {n_features} features:")
        print(f"   Target edges: {target_edges}")
        print(f"   Max possible: {len(all_correlations)}")
        
        if target_edges == 0 or len(all_correlations) == 0:
            return torch.empty((2, 0), dtype=torch.long), torch.empty(0)
        
        # 高效边选择
        edge_list, edge_weights_list = self._select_top_edges(
            abs_corr, all_correlations, target_edges
        )
        
        if len(edge_list) == 0:
            return torch.empty((2, 0), dtype=torch.long), torch.empty(0)
        
        # 转换为PyTorch格式
        edge_index = torch.tensor(np.array(edge_list).T, dtype=torch.long)
        edge_weights = torch.tensor(edge_weights_list, dtype=torch.float32)
        
        # 统计信息
        actual_edges = len(edge_list) // 2  # 无向边数
        connectivity = (actual_edges / len(all_correlations)) * 100
        
        print(f"   Actual edges: {actual_edges}")
        print(f"   Connectivity: {connectivity:.1f}%")
        print(f"   Weight range: [{edge_weights.min():.3f}, {edge_weights.max():.3f}]")
        
        return edge_index, edge_weights
    
    def _calculate_optimal_edge_count(self, n_features: int, all_correlations: np.ndarray) -> int:
        """智能计算最优边数"""
        # 方法1：配置指定
        if 'target_static_edges' in self.config:
            return min(self.config['target_static_edges'], len(all_correlations))
        
        # 方法2：基于特征数的启发式规则
        if n_features <= 20:
            # 小规模：保持较高连通性
            target_ratio = 0.3
        elif n_features <= 50:
            # 中等规模：平衡连通性和效率
            target_ratio = 0.15
        else:
            # 大规模：降低连通性避免过密
            target_ratio = 0.08
        
        heuristic_edges = int(len(all_correlations) * target_ratio)
        
        # 方法3：基于相关性分布的自适应计算
        if len(all_correlations) > 0:
            # 找到显著相关性的阈值
            sorted_corr = np.sort(all_correlations)[::-1]
            
            # 使用膝点检测找到合适的边数
            if len(sorted_corr) > 10:
                # 计算相关性的梯度变化
                diff = np.diff(sorted_corr)
                if len(diff) > 5:
                    # 找到梯度变化最大的点作为截断点
                    knee_point = np.argmax(np.abs(diff)) + 1
                    adaptive_edges = min(knee_point, len(all_correlations) // 2)
                else:
                    adaptive_edges = heuristic_edges
            else:
                adaptive_edges = len(all_correlations)
        else:
            adaptive_edges = 0
        
        # 综合决策
        target_edges = min(heuristic_edges, adaptive_edges)
        target_edges = max(1, min(target_edges, len(all_correlations)))
        
        return target_edges
    
    def _select_top_edges(self, abs_corr: np.ndarray, all_correlations: np.ndarray, 
                         target_edges: int) -> Tuple[List, List]:
        """高效选择top-k边"""
        # 使用numpy的argpartition进行高效top-k选择
        if target_edges >= len(all_correlations):
            # 如果目标边数大于等于所有边，直接使用所有边
            threshold = 0.0
        else:
            # 使用argpartition找到第k大的元素
            kth_largest_idx = np.argpartition(all_correlations, -target_edges)[-target_edges]
            threshold = all_correlations[kth_largest_idx]
        
        # 构建边列表
        edge_list = []
        edge_weights_list = []
        
        rows, cols = np.where(abs_corr >= threshold)
        correlations = abs_corr[rows, cols]
        
        # 只保留上三角部分（避免重复）
        upper_mask = rows < cols
        rows = rows[upper_mask]
        cols = cols[upper_mask]
        correlations = correlations[upper_mask]
        
        # 按相关性排序并选择top-k
        if len(correlations) > target_edges:
            top_indices = np.argpartition(correlations, -target_edges)[-target_edges:]
            rows = rows[top_indices]
            cols = cols[top_indices]
            correlations = correlations[top_indices]
        
        # 构建双向边
        for i, j, weight in zip(rows, cols, correlations):
            edge_list.extend([(i, j), (j, i)])
            edge_weights_list.extend([weight, weight])
        
        return edge_list, edge_weights_list

    def build_multilevel_static_graph_controlled(self, data: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        构建边数可控的多层次静态图（修正版）
        """
        data_clean = self._handle_nan_for_fitting(data)
        correlation_matrix = np.corrcoef(data_clean.T)
        correlation_matrix = np.nan_to_num(correlation_matrix, nan=0.0)

        # 获取目标边数
        target_edges = self.config.get('target_static_edges', 250)
        max_edges = self.config.get('max_static_edges', 300)
        min_edges = self.config.get('min_static_edges', 200)

        print(f"多层次图构建 - 目标边数: {target_edges}")

        # 1. 收集所有可能的边及其权重
        all_edges = []
        abs_corr = np.abs(correlation_matrix)

        # 基于相关性的边
        upper_triangle_indices = np.triu_indices_from(abs_corr, k=1)
        for idx in range(len(upper_triangle_indices[0])):
            i, j = upper_triangle_indices[0][idx], upper_triangle_indices[1][idx]
            corr_weight = abs_corr[i, j]
            if corr_weight > 0.1:  # 基本阈值过滤
                all_edges.append((i, j, corr_weight, 'correlation'))

        # 基于互信息的边（如果启用）
        if self.use_multilevel_graph:
            print("计算互信息矩阵（简化版）...")
            # 只对高相关性的边计算互信息
            high_corr_mask = abs_corr > 0.3
            high_corr_indices = np.where(high_corr_mask)

            for idx in range(len(high_corr_indices[0])):
                i, j = high_corr_indices[0][idx], high_corr_indices[1][idx]
                if i < j:  # 只考虑上三角
                    try:
                        if len(np.unique(data_clean[:, j])) > 1:
                            mi_score = mutual_info_regression(
                                data_clean[:, [i]], data_clean[:, j]
                            )[0]
                            if mi_score > 0.1:
                                # 互信息边使用调整后的权重
                                mi_weight = min(mi_score * 0.8, 0.9)
                                all_edges.append((i, j, mi_weight, 'mutual_info'))
                    except:
                        pass

        # 基于因果关系的边（如果启用）
        if self.use_causal_edges:
            causal_adj = self._build_causal_graph(data_clean)
            causal_indices = np.where(causal_adj > 0)
            for idx in range(len(causal_indices[0])):
                i, j = causal_indices[0][idx], causal_indices[1][idx]
                if i < j:  # 只考虑上三角，避免重复
                    # 因果边使用固定权重
                    causal_weight = 0.6  # 固定权重
                    all_edges.append((i, j, causal_weight, 'causal'))

        # 2. 去重：对每对节点，只保留权重最高的边
        edge_dict = {}
        for i, j, weight, edge_type in all_edges:
            key = (min(i, j), max(i, j))
            if key not in edge_dict or weight > edge_dict[key][0]:
                edge_dict[key] = (weight, edge_type)

        print(f"去重后候选边数: {len(edge_dict)}")

        # 3. 按权重排序并选择前target_edges条
        sorted_edges = sorted(edge_dict.items(), key=lambda x: x[1][0], reverse=True)

        # 确保不超过目标边数
        actual_target = min(target_edges, len(sorted_edges))
        selected_edges = sorted_edges[:actual_target]

        print(f"实际选择边数: {len(selected_edges)} (目标: {target_edges})")

        # 统计边类型
        edge_type_count = {}
        for (i, j), (weight, edge_type) in selected_edges:
            edge_type_count[edge_type] = edge_type_count.get(edge_type, 0) + 1

        print(f"边选择统计:")
        for edge_type, count in edge_type_count.items():
            print(f"  {edge_type}: {count}条")

        # 4. 构建最终边列表和权重（修正关键部分）
        edge_list = []
        weight_list = []

        for (i, j), (weight, edge_type) in selected_edges:
            # 使用原始相关系数作为边权重
            original_weight = abs_corr[i, j]

            # 添加双向边 (i->j 和 j->i)
            edge_list.extend([(i, j), (j, i)])
            weight_list.extend([original_weight, original_weight])

        # 5. 转换为PyTorch格式
        if len(edge_list) == 0:
            return torch.empty((2, 0), dtype=torch.long), torch.empty(0)

        edge_array = np.array(edge_list).T  # 转置得到 [2, num_edges]
        edge_index = torch.tensor(edge_array, dtype=torch.long)
        edge_weights = torch.tensor(weight_list, dtype=torch.float32)

        # 计算统计信息（修正边数计算）
        actual_undirected_edges = len(selected_edges)  # 无向边数
        actual_directed_edges = len(edge_list)  # 有向边数（应该是无向边的2倍）
        max_possible_edges = data.shape[1] * (data.shape[1] - 1) // 2
        connectivity = (actual_undirected_edges / max_possible_edges) * 100

        print(f"最终图统计:")
        print(f"  无向边数: {actual_undirected_edges}")
        print(f"  有向边数: {actual_directed_edges}")
        print(f"  连通性: {connectivity:.1f}%")
        print(f"  目标达成: {'✓' if min_edges <= actual_undirected_edges <= max_edges else '✗'}")

        return edge_index, edge_weights

    def build_static_graph(self, data: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """构建静态图结构（修正版）"""
        if data.shape[1] < 2:
            warnings.warn("Data has less than 2 features, creating empty graph")
            return torch.empty((2, 0), dtype=torch.long), torch.empty(0)

        # 优先级判断：边数控制 > 多层次图 > 自适应阈值 > 原始方法
        if ('target_static_edges' in self.config or
                'max_static_edges' in self.config or
                'target_edges' in self.config):
            # 使用精确边数控制
            if self.use_multilevel_graph:
                return self.build_multilevel_static_graph_controlled(data)
            else:
                return self.build_adaptive_static_graph(data)
        elif self.use_multilevel_graph:
            return self.build_multilevel_static_graph(data)
        elif self.use_adaptive_threshold:
            return self.build_adaptive_static_graph(data)
        else:
            # 原始基于相关性的方法
            return self._build_original_correlation_graph(data)



    def validate_graph_quality(self, static_edge_index: torch.Tensor, num_features: int) -> Dict:
        """验证图质量"""
        # 修正：计算无向边数
        directed_edges = static_edge_index.shape[1]
        undirected_edges = directed_edges // 2  # 假设边是对称的

        # 创建NetworkX图进行分析
        G = nx.Graph()
        G.add_nodes_from(range(num_features))

        if directed_edges > 0:
            edge_list = static_edge_index.T.numpy()
            # 只添加一半的边（因为是无向图）
            unique_edges = set()
            for edge in edge_list:
                i, j = edge[0], edge[1]
                unique_edges.add((min(i, j), max(i, j)))
            G.add_edges_from(list(unique_edges))

        # 计算图统计指标
        num_components = nx.number_connected_components(G)
        if num_components > 0:
            largest_component_size = len(max(nx.connected_components(G), key=len))
        else:
            largest_component_size = 0

        avg_degree = 2 * undirected_edges / num_features if num_features > 0 else 0
        max_possible_edges = num_features * (num_features - 1) // 2
        connectivity = (undirected_edges / max_possible_edges) * 100 if max_possible_edges > 0 else 0

        # 图质量评估
        quality_score = 0
        quality_issues = []

        if num_components <= 3:
            quality_score += 30
        elif num_components <= 10:
            quality_score += 20
            quality_issues.append(f"图分割较多 ({num_components}个连通分量)")
        else:
            quality_issues.append(f"⚠️ 图过于稀疏 ({num_components}个连通分量)")

        if undirected_edges >= 100:
            quality_score += 30
        elif undirected_edges >= 50:
            quality_score += 20
            quality_issues.append("边数偏少，可能影响信息传播")
        else:
            quality_issues.append("⚠️ 边数过少，建议增加图连接")

        if largest_component_size >= num_features * 0.8:
            quality_score += 25
        elif largest_component_size >= num_features * 0.5:
            quality_score += 15
            quality_issues.append("主连通分量覆盖率偏低")
        else:
            quality_issues.append("⚠️ 主连通分量过小")

        if 2 <= avg_degree <= 10:
            quality_score += 15
        else:
            quality_issues.append(f"平均度不理想 (当前: {avg_degree:.2f})")

        # 生成建议
        recommendations = []
        if connectivity < 5:
            recommendations.append("建议降低correlation_threshold或启用adaptive_threshold")
        if num_components > 5:
            recommendations.append("建议启用multilevel_graph以增加连通性")
        if undirected_edges < 100:
            recommendations.append("建议启用causal_edges增加领域知识")

        return {
            'static_edges': undirected_edges,  # 返回无向边数
            'directed_edges': directed_edges,  # 添加有向边数信息
            'num_components': num_components,
            'largest_component_size': largest_component_size,
            'avg_degree': avg_degree,
            'connectivity_percent': connectivity,
            'quality_score': quality_score,
            'quality_issues': quality_issues,
            'recommendations': recommendations
        }

    # 保持其他原有方法不变...
    def create_temporal_windows(self, data: np.ndarray, labels: np.ndarray) -> List[Dict]:
        """创建时间窗口序列"""
        if data.shape[0] < self.look_window:
            raise ValueError(f"Data length {data.shape[0]} is less than look_window {self.look_window}")

        seq_length, num_features = data.shape
        windows = []

        # 计算可生成的窗口数量
        max_start = seq_length - self.look_window
        num_windows = max_start // self.stride_window + 1

        for i in range(num_windows):
            start_idx = i * self.stride_window
            end_idx = start_idx + self.look_window

            if end_idx > seq_length:
                break

            # 时间窗口数据 [look_window, num_features]
            window_data = data[start_idx:end_idx]
            window_labels = labels[start_idx:end_idx] if len(labels) > start_idx else np.zeros(self.look_window)

            # 确保标签长度匹配
            if len(window_labels) < self.look_window:
                # 扩展标签
                pad_length = self.look_window - len(window_labels)
                window_labels = np.pad(window_labels, (0, pad_length), mode='constant', constant_values=0)
            elif len(window_labels) > self.look_window:
                # 截断标签
                window_labels = window_labels[:self.look_window]

            # 时间戳（归一化到[0,1]）
            timestamps = torch.linspace(0, 1, self.look_window)

            windows.append({
                'node_features': torch.tensor(window_data, dtype=torch.float32),  # [T, N]
                'labels': torch.tensor(window_labels, dtype=torch.float32),      # [T]
                'timestamps': timestamps,                                        # [T]
                'window_id': i,
                'start_idx': start_idx,
                'end_idx': end_idx
            })

        return windows

    def add_temporal_edges(self, window_data: torch.Tensor,
                           static_edge_index: torch.Tensor,
                           static_edge_weights: torch.Tensor,
                           timestamps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """为时间窗口添加时间边"""
        look_window, num_nodes = window_data.shape

        if look_window < 2:
            # 时间窗口太小，无法创建时间边
            return torch.empty((2, 0), dtype=torch.long), torch.empty(0), torch.empty(0)

        all_edges = []
        all_weights = []
        all_types = []

        # 1. 自时间边 (Self-temporal edges)
        for t in range(look_window - 1):
            # 连接 t 时刻和 t+1 时刻的相同节点
            source_nodes = torch.arange(num_nodes) + t * num_nodes
            target_nodes = torch.arange(num_nodes) + (t + 1) * num_nodes

            self_edges = torch.stack([source_nodes, target_nodes])
            all_edges.append(self_edges)

            # 时间衰减权重
            time_diff = timestamps[t + 1] - timestamps[t] if t + 1 < len(timestamps) else torch.tensor(1.0 / look_window)
            decay_weight = torch.exp(-self.decay_param * time_diff)
            self_weights = torch.full((num_nodes,), decay_weight.item())
            all_weights.append(self_weights)

            # 边类型：0表示自时间边
            edge_types = torch.zeros(num_nodes)
            all_types.append(edge_types)

        # 2. 邻居时间边 (Neighbor-temporal edges)
        if static_edge_index.size(1) > 0:
            for t in range(look_window - 1):
                # 为每个静态边创建时间版本
                source_nodes = static_edge_index[0] + t * num_nodes
                target_nodes = static_edge_index[1] + (t + 1) * num_nodes

                neighbor_edges = torch.stack([source_nodes, target_nodes])
                all_edges.append(neighbor_edges)

                # 使用静态权重 × 时间衰减
                time_diff = timestamps[t + 1] - timestamps[t] if t + 1 < len(timestamps) else torch.tensor(1.0 / look_window)
                decay_weight = torch.exp(-self.decay_param * time_diff)
                neighbor_weights = static_edge_weights * decay_weight.item()
                all_weights.append(neighbor_weights)

                # 边类型：1表示邻居时间边
                edge_types = torch.ones(static_edge_index.size(1))
                all_types.append(edge_types)

        # 3. 合并所有边
        if all_edges:
            edge_index = torch.cat(all_edges, dim=1)
            edge_weights = torch.cat(all_weights)
            edge_types = torch.cat(all_types)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_weights = torch.empty(0)
            edge_types = torch.empty(0)

        return edge_index, edge_weights, edge_types

    # 保持其他方法不变...
    def simulate_missing_values(self, windows: List[Dict]) -> List[Dict]:
        """模拟缺失值"""
        if self.missing_rate == 0 or len(windows) == 0:
            return windows

        generator = torch.Generator().manual_seed(self.missing_seed)

        for window in windows:
            node_features = window['node_features']  # [T, N]
            T, N = node_features.shape
            complete_node_features = node_features.clone()
            missing_mask = torch.ones_like(node_features, dtype=torch.float32)

            # 随机选择缺失点
            total_points = T * N
            num_missing = int(total_points * self.missing_rate)

            if num_missing > 0:
                flat_indices = torch.randperm(total_points, generator=generator)[:num_missing]

                # 转换为2D索引
                missing_t = flat_indices // N
                missing_n = flat_indices % N

                # 设置为NaN
                node_features[missing_t, missing_n] = float('nan')
                missing_mask[missing_t, missing_n] = 0.0

                # 为了保证模型训练可运行，将缺失值按规范策略回填，同时保留掩码。
                if self.missing_fill_strategy == 'zero':
                    node_features[missing_t, missing_n] = 0.0
                elif self.missing_fill_strategy == 'forward_fill':
                    for t_idx, n_idx in zip(missing_t.tolist(), missing_n.tolist()):
                        if t_idx > 0:
                            node_features[t_idx, n_idx] = node_features[t_idx - 1, n_idx]
                        else:
                            node_features[t_idx, n_idx] = 0.0
                else:
                    raise ValueError(
                        f"Unsupported missing_fill_strategy: {self.missing_fill_strategy}"
                    )

            window.update({
                'complete_node_features': complete_node_features,
                'missing_mask': missing_mask,
                'missing_metadata': {
                    'missing_rate': self.missing_rate,
                    'missing_type': self.missing_type,
                    'missing_seed': self.missing_seed,
                    'missing_fill_strategy': self.missing_fill_strategy,
                }
            })

        return windows

    def prepare_dual_path_labels(self, windows: List[Dict]) -> List[Dict]:
        """为重构+预测双路径准备标签"""
        for window in windows:
            node_features = window['node_features']  # [T, N]
            labels = window['labels']  # [T]

            # 重构目标优先使用缺失前的完整数据，以便在缺失场景下保持可学习目标。
            reconstruction_source = window.get('complete_node_features', node_features)
            reconstruction_target = reconstruction_source.clone()

            # 预测目标：窗口的异常标签（用于异常检测）
            if len(labels) > 0:
                # 使用窗口中是否包含异常作为预测目标
                prediction_target = torch.max(labels)  # 如果窗口中有任何异常，则为异常
            else:
                prediction_target = torch.tensor(0.0)

            window.update({
                'reconstruction_target': reconstruction_target,
                'prediction_target': prediction_target
            })

        return windows

    def split_dataset(self, windows: List[Dict],
                      train_ratio: float = 0.7,
                      val_ratio: float = 0.15) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """划分数据集（严格按时间顺序）"""
        if len(windows) == 0:
            return [], [], []

        total_windows = len(windows)
        train_size = int(total_windows * train_ratio)
        val_size = int(total_windows * val_ratio)

        # 确保每个集合至少有一个样本
        if train_size == 0:
            train_size = 1
        if val_size == 0 and total_windows > 1:
            val_size = 1

        # 严格按时间顺序划分
        train_windows = windows[:train_size]
        val_windows = windows[train_size:train_size + val_size]
        test_windows = windows[train_size + val_size:]

        return train_windows, val_windows, test_windows

    def process_single_dataset(self, data: np.ndarray, labels: np.ndarray) -> Dict:
        """处理单个数据集（如ICAD）"""
        # 1. 数据标准化
        data_norm, _ = self.normalize_data(data)

        # 2. 构建静态图
        static_edge_index, static_edge_weights = self.build_static_graph(data_norm)

        # 3. 图质量验证
        graph_quality = self.validate_graph_quality(static_edge_index, data.shape[1])

        # 4. 创建时间窗口
        windows = self.create_temporal_windows(data_norm, labels)

        if len(windows) == 0:
            raise ValueError("No windows created. Check look_window and data length.")

        # 5. 添加时间边
        for window in windows:
            edge_index, edge_weights, edge_types = self.add_temporal_edges(
                window['node_features'],
                static_edge_index,
                static_edge_weights,
                window['timestamps']
            )
            window.update({
                'edge_index': edge_index,
                'edge_weights': edge_weights,
                'edge_types': edge_types
            })

        # 6. 模拟缺失值
        windows = self.simulate_missing_values(windows)

        # 7. 准备双路径标签
        windows = self.prepare_dual_path_labels(windows)

        # 8. 数据集划分
        train_windows, val_windows, test_windows = self.split_dataset(windows)

        return {
            'train': train_windows,
            'val': val_windows,
            'test': test_windows,
            'static_graph': {
                'edge_index': static_edge_index,
                'edge_weights': static_edge_weights
            },
            'num_features': data.shape[1],
            'scaler': self.scaler,
            'graph_quality': graph_quality,  # 新增图质量信息
            'statistics': {
                'total_windows': len(windows),
                'train_windows': len(train_windows),
                'val_windows': len(val_windows),
                'test_windows': len(test_windows),
                'num_features': data.shape[1],
                'data_length': data.shape[0]
            }
        }

    def process_split_dataset(self, train_data: np.ndarray, train_labels: np.ndarray,
                              test_data: np.ndarray, test_labels: np.ndarray) -> Dict:
        """处理已分割的数据集（如SWAT、WADI）"""
        # 1. 数据标准化
        train_data_norm, test_data_norm = self.normalize_data(train_data, test_data)

        # 2. 构建静态图（基于训练数据）
        static_edge_index, static_edge_weights = self.build_static_graph(train_data_norm)

        # 3. 图质量验证
        graph_quality = self.validate_graph_quality(static_edge_index, train_data.shape[1])

        # 4. 创建时间窗口
        train_windows = self.create_temporal_windows(train_data_norm, train_labels)
        test_windows = self.create_temporal_windows(test_data_norm, test_labels)

        if len(train_windows) == 0:
            raise ValueError("No training windows created. Check look_window and data length.")

        # 5. 添加时间边
        all_windows = train_windows + test_windows
        for window in all_windows:
            edge_index, edge_weights, edge_types = self.add_temporal_edges(
                window['node_features'],
                static_edge_index,
                static_edge_weights,
                window['timestamps']
            )
            window.update({
                'edge_index': edge_index,
                'edge_weights': edge_weights,
                'edge_types': edge_types
            })

        # 6. 模拟缺失值
        all_windows = self.simulate_missing_values(all_windows)

        # 7. 准备双路径标签
        all_windows = self.prepare_dual_path_labels(all_windows)

        # 8. 重新分割（测试集的一半作为验证集）
        train_final = all_windows[:len(train_windows)]
        test_all = all_windows[len(train_windows):]

        if len(test_all) > 1:
            val_size = len(test_all) // 2
            val_final = test_all[:val_size]
            test_final = test_all[val_size:]
        else:
            val_final = test_all[:1] if test_all else []
            test_final = test_all[1:] if len(test_all) > 1 else []

        return {
            'train': train_final,
            'val': val_final,
            'test': test_final,
            'static_graph': {
                'edge_index': static_edge_index,
                'edge_weights': static_edge_weights
            },
            'num_features': train_data.shape[1],
            'scaler': self.scaler,
            'graph_quality': graph_quality,  # 新增图质量信息
            'statistics': {
                'total_windows': len(all_windows),
                'train_windows': len(train_final),
                'val_windows': len(val_final),
                'test_windows': len(test_final),
                'num_features': train_data.shape[1],
                'train_data_length': train_data.shape[0],
                'test_data_length': test_data.shape[0]
            }
        }

    def process_complete_pipeline(self, raw_data: Dict) -> Dict:
        """完整的数据处理流程"""
        if raw_data['dataset_type'] == 'single':
            # 单个数据集情况（ICAD）
            return self.process_single_dataset(raw_data['data'], raw_data['labels'])
        elif raw_data['dataset_type'] == 'split':
            # 已分割数据集情况（SWAT、WADI）
            return self.process_split_dataset(
                raw_data['train_data'], raw_data['train_labels'],
                raw_data['test_data'], raw_data['test_labels']
            )
        else:
            raise ValueError(f"Unknown dataset_type: {raw_data['dataset_type']}")

    def process_enhanced_pipeline(self, raw_data: Dict) -> Dict:
        """增强版数据处理流程 - 支持更多数据集类型"""
        if raw_data['dataset_type'] == 'enhanced_split':
            # 增强版分割数据集（包含验证集）
            return self._process_enhanced_split_dataset(raw_data)
        else:
            # 回退到标准流程
            return self.process_complete_pipeline(raw_data)

    def _process_enhanced_split_dataset(self, raw_data: Dict) -> Dict:
        """处理增强版分割数据集"""
        train_data = raw_data['train_data']
        train_labels = raw_data['train_labels']
        val_data = raw_data['val_data']
        val_labels = raw_data['val_labels']
        test_data = raw_data['test_data']
        test_labels = raw_data['test_labels']

        # 1. 数据标准化（基于训练数据）
        all_train_data = np.vstack([train_data, val_data])
        all_train_data_norm, _ = self.normalize_data(all_train_data)

        # 分别标准化各个集合
        train_size = len(train_data)
        train_data_norm = all_train_data_norm[:train_size]
        val_data_norm = all_train_data_norm[train_size:]
        test_data_norm = self.scaler.transform(test_data)

        # 2. 构建静态图（基于所有训练数据）
        static_edge_index, static_edge_weights = self.build_static_graph(all_train_data)

        # 3. 图质量验证
        graph_quality = self.validate_graph_quality(static_edge_index, train_data.shape[1])

        # 4. 创建时间窗口
        train_windows = self.create_temporal_windows(train_data_norm, train_labels)
        val_windows = self.create_temporal_windows(val_data_norm, val_labels)
        test_windows = self.create_temporal_windows(test_data_norm, test_labels)

        # 5. 添加时间边
        all_windows = train_windows + val_windows + test_windows
        for window in all_windows:
            edge_index, edge_weights, edge_types = self.add_temporal_edges(
                window['node_features'],
                static_edge_index,
                static_edge_weights,
                window['timestamps']
            )
            window.update({
                'edge_index': edge_index,
                'edge_weights': edge_weights,
                'edge_types': edge_types
            })

        # 6. 模拟缺失值
        all_windows = self.simulate_missing_values(all_windows)

        # 7. 准备双路径标签
        all_windows = self.prepare_dual_path_labels(all_windows)

        # 8. 重新分割窗口
        train_final = all_windows[:len(train_windows)]
        val_final = all_windows[len(train_windows):len(train_windows)+len(val_windows)]
        test_final = all_windows[len(train_windows)+len(val_windows):]

        return {
            'train': train_final,
            'val': val_final,
            'test': test_final,
            'static_graph': {
                'edge_index': static_edge_index,
                'edge_weights': static_edge_weights
            },
            'num_features': train_data.shape[1],
            'scaler': self.scaler,
            'graph_quality': graph_quality,
            'statistics': {
                'total_windows': len(all_windows),
                'train_windows': len(train_final),
                'val_windows': len(val_final),
                'test_windows': len(test_final),
                'num_features': train_data.shape[1],
                'train_data_length': train_data.shape[0],
                'val_data_length': val_data.shape[0],
                'test_data_length': test_data.shape[0]
            }
        }
