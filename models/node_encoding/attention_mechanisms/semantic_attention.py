"""
语义级注意力机制 (完全修正版)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticLevelAttention(nn.Module):
    """语义级注意力机制 - 完全修正版"""

    def __init__(self, hidden_dim: int, num_edge_types: int, dropout: float = 0.1):
        super(SemanticLevelAttention, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_edge_types = num_edge_types

        # 边类型投影
        self.edge_projections = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim)
            for _ in range(num_edge_types)
        ])

        # 注意力权重计算
        self.attention_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_edge_types)
        )

        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_embeddings: torch.Tensor, edge_types: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            node_embeddings: [B, N, D] 节点嵌入
            edge_types: [E] 边类型（用于权重计算）
        """

        B, N, D = node_embeddings.shape
        residual = node_embeddings

        # 为每种边类型计算投影
        type_embeddings = []
        for edge_type in range(self.num_edge_types):
            projected = self.edge_projections[edge_type](node_embeddings)
            type_embeddings.append(projected)

        # 堆叠: [B, N, num_edge_types, D]
        stacked = torch.stack(type_embeddings, dim=2)

        # 计算注意力权重
        attention_weights = self.attention_net(node_embeddings)  # [B, N, num_edge_types]
        attention_weights = F.softmax(attention_weights, dim=-1)

        # 加权融合
        weighted = torch.sum(stacked * attention_weights.unsqueeze(-1), dim=2)  # [B, N, D]

        # 融合和残差连接
        output = self.fusion(weighted)
        output = self.dropout(output)
        output = self.layer_norm(residual + output)

        return output