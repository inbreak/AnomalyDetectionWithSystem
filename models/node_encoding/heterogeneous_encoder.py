"""
异构节点编码器 (完全修正版)
"""

import torch
import torch.nn as nn
from typing import Optional, List
import math


class HeterogeneousNodeEncoder(nn.Module):
    """异构节点编码器 - 修正所有维度和计算问题"""

    def __init__(self, input_dim: int, hidden_dim: int,
                 continuous_indices: Optional[List[int]] = None,
                 discrete_indices: Optional[List[int]] = None):
        super(HeterogeneousNodeEncoder, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # 设置特征索引
        self.continuous_indices = continuous_indices or list(range(min(40, input_dim)))
        self.discrete_indices = discrete_indices or []

        # 验证索引
        all_indices = set(self.continuous_indices + self.discrete_indices)
        if len(all_indices) != len(self.continuous_indices) + len(self.discrete_indices):
            raise ValueError("Feature indices overlap")

        # 构建编码器
        self._build_encoders()

        # 位置编码
        self.register_buffer('pos_encoding', self._create_position_encoding())

    def _build_encoders(self):
        """构建编码器网络"""

        # 连续特征编码器
        if len(self.continuous_indices) > 0:
            self.continuous_encoder = nn.Sequential(
                nn.Linear(len(self.continuous_indices), self.hidden_dim // 2),
                nn.ReLU(),
                nn.LayerNorm(self.hidden_dim // 2),
                nn.Dropout(0.1)
            )
        else:
            self.continuous_encoder = None

        # 离散特征编码器
        if len(self.discrete_indices) > 0:
            self.discrete_encoder = nn.Sequential(
                nn.Linear(len(self.discrete_indices), self.hidden_dim // 2),
                nn.ReLU(),
                nn.LayerNorm(self.hidden_dim // 2),
                nn.Dropout(0.1)
            )
        else:
            self.discrete_encoder = None

        # 融合层
        if self.continuous_encoder is not None and self.discrete_encoder is not None:
            fusion_input_dim = self.hidden_dim  # 两个 hidden_dim//2 拼接
        else:
            fusion_input_dim = self.hidden_dim // 2

        self.fusion_layer = nn.Sequential(
            nn.Linear(fusion_input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Dropout(0.1)
        )

        # 通用编码器（备用）
        self.universal_encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_dim)
        )

    def _create_position_encoding(self) -> torch.Tensor:
        """创建位置编码"""
        pe = torch.zeros(self.input_dim, self.hidden_dim)
        position = torch.arange(0, self.input_dim, dtype=torch.float).unsqueeze(1)

        div_term = torch.exp(torch.arange(0, self.hidden_dim, 2).float() *
                             -(math.log(10000.0) / self.hidden_dim))

        pe[:, 0::2] = torch.sin(position * div_term)
        if self.hidden_dim % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        return pe

    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            node_features: [B, T, F] 输入特征
        Returns:
            feature_embeddings: [B, T, F, D] 特征嵌入
        """

        B, T, F = node_features.shape

        # 重塑为2D处理
        flat_features = node_features.view(-1, F)  # [B*T, F]

        encoded_parts = []

        # 编码连续特征
        if self.continuous_encoder is not None:
            continuous_data = flat_features[:, self.continuous_indices]
            continuous_encoded = self.continuous_encoder(continuous_data)
            encoded_parts.append(continuous_encoded)

        # 编码离散特征
        if self.discrete_encoder is not None:
            discrete_data = flat_features[:, self.discrete_indices]
            discrete_encoded = self.discrete_encoder(discrete_data)
            encoded_parts.append(discrete_encoded)

        # 融合编码
        if len(encoded_parts) > 0:
            if len(encoded_parts) == 2:
                concatenated = torch.cat(encoded_parts, dim=-1)
            else:
                concatenated = encoded_parts[0]
            global_encoding = self.fusion_layer(concatenated)
        else:
            # 使用通用编码器
            global_encoding = self.universal_encoder(flat_features)

        # 重塑回时间维度
        global_encoding = global_encoding.view(B, T, self.hidden_dim)

        # 为每个特征创建嵌入: [B, T, F, D]
        feature_embeddings = global_encoding.unsqueeze(2).expand(B, T, F, -1)

        # 添加位置编码
        feature_embeddings = feature_embeddings + self.pos_encoding.unsqueeze(0).unsqueeze(0)

        return feature_embeddings