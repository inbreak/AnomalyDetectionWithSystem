"""
同构节点编码器
简化版本的节点特征映射
"""

import torch
import torch.nn as nn


class HomogeneousNodeEncoder(nn.Module):
    """
    同构节点编码器

    对所有节点应用相同的映射变换
    H^(0)_v^t = W · X_v^t
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super(HomogeneousNodeEncoder, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # 统一的特征映射层
        self.feature_transform = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1)
        )

        # 可选的深度变换
        self.deep_transform = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 残差连接
        self.use_residual = hidden_dim == input_dim

    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            node_features: [batch_size, time_steps, num_nodes] 或 [batch_size, time_steps, num_features]

        Returns:
            encoded_features: [batch_size, time_steps, num_nodes, hidden_dim]
        """

        # 处理输入维度
        if len(node_features.shape) == 3:
            batch_size, time_steps, num_nodes = node_features.shape
            # 对于同构图，直接使用所有特征作为每个节点的特征
            # [B, T, N] -> [B, T, N, N] (每个节点看到所有特征)
            input_features = node_features.unsqueeze(-1).expand(-1, -1, -1, self.input_dim)
        else:
            input_features = node_features

        # 应用特征变换
        encoded_features = self.feature_transform(input_features)

        # 深度变换
        deep_features = self.deep_transform(encoded_features)

        # 残差连接(如果维度匹配)
        if self.use_residual:
            encoded_features = encoded_features + deep_features
        else:
            encoded_features = deep_features

        return encoded_features