"""
节点级注意力机制 (完全修正版)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# 处理torch_geometric依赖
try:
    from torch_geometric.utils import scatter, softmax as pyg_softmax

    HAS_TORCH_GEOMETRIC = True
except ImportError:
    HAS_TORCH_GEOMETRIC = False
    print("Warning: torch_geometric not found, using fallback implementation")


class NodeLevelAttention(nn.Module):
    """节点级注意力机制 - 完全修正版"""

    def __init__(self, hidden_dim: int, num_edge_types: int, num_heads: int = 8, dropout: float = 0.1):
        super(NodeLevelAttention, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_edge_types = num_edge_types
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout

        assert hidden_dim % num_heads == 0, f"hidden_dim {hidden_dim} not divisible by num_heads {num_heads}"

        # 边类型特定的变换
        self.edge_transforms = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim)
            for _ in range(num_edge_types)
        ])

        # 注意力计算
        self.attention_proj = nn.Linear(hidden_dim * 2, num_heads)

        # 输出投影
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, node_embeddings: torch.Tensor, edge_index: torch.Tensor,
                edge_weights: torch.Tensor, edge_types: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            node_embeddings: [B, N, D] 节点嵌入
            edge_index: [2, E] 边索引
            edge_weights: [E] 边权重
            edge_types: [E] 边类型
        """

        B, N, D = node_embeddings.shape

        if edge_index.size(1) == 0:
            return self.layer_norm(node_embeddings)

        residual = node_embeddings
        outputs = []

        # 为每种边类型计算注意力
        for edge_type in range(self.num_edge_types):
            type_mask = (edge_types == edge_type)
            if not type_mask.any():
                continue

            type_output = self._compute_type_attention(
                node_embeddings, edge_index[:, type_mask],
                edge_weights[type_mask], edge_type
            )
            outputs.append(type_output)

        if outputs:
            combined = torch.stack(outputs, dim=0).mean(dim=0)
        else:
            combined = torch.zeros_like(node_embeddings)

        # 输出投影和残差连接
        output = self.output_proj(combined)
        output = self.dropout_layer(output)
        output = self.layer_norm(residual + output)

        return output

    def _compute_type_attention(self, embeddings: torch.Tensor, edge_index: torch.Tensor,
                                edge_weights: torch.Tensor, edge_type: int) -> torch.Tensor:
        """计算特定边类型的注意力"""

        B, N, D = embeddings.shape
        E = edge_index.size(1)

        if E == 0:
            return torch.zeros_like(embeddings)

        # 应用边类型变换
        transformed = self.edge_transforms[edge_type](embeddings)  # [B, N, D]

        # 并行处理所有batch
        batch_outputs = []
        for b in range(B):
            batch_output = self._attention_single_batch(
                transformed[b], edge_index, edge_weights
            )
            batch_outputs.append(batch_output)

        return torch.stack(batch_outputs, dim=0)

    def _attention_single_batch(self, embeddings: torch.Tensor, edge_index: torch.Tensor,
                                edge_weights: torch.Tensor) -> torch.Tensor:
        """单个batch的注意力计算"""

        N, D = embeddings.shape
        E = edge_index.size(1)

        if E == 0:
            return torch.zeros_like(embeddings)

        # 获取源节点和目标节点特征
        src_nodes, tgt_nodes = edge_index[0], edge_index[1]
        src_features = embeddings[src_nodes]  # [E, D]
        tgt_features = embeddings[tgt_nodes]  # [E, D]

        # 计算注意力分数
        edge_features = torch.cat([src_features, tgt_features], dim=-1)  # [E, 2D]
        attention_logits = self.attention_proj(edge_features)  # [E, num_heads]

        # 结合边权重
        edge_weights_expanded = edge_weights.unsqueeze(-1).expand(-1, self.num_heads)
        attention_logits = attention_logits * edge_weights_expanded

        # Softmax归一化
        if HAS_TORCH_GEOMETRIC:
            attention_weights = pyg_softmax(attention_logits.view(-1),
                                            tgt_nodes.repeat_interleave(self.num_heads),
                                            num_nodes=N).view(E, self.num_heads)
        else:
            # 回退实现
            attention_weights = self._manual_softmax(attention_logits, tgt_nodes, N)

        # 聚合特征
        aggregated = torch.zeros(N, D, device=embeddings.device)

        for h in range(self.num_heads):
            head_weights = attention_weights[:, h]  # [E]
            weighted_features = src_features * head_weights.unsqueeze(-1)  # [E, D]

            # 聚合到目标节点
            if HAS_TORCH_GEOMETRIC:
                head_aggregated = scatter(weighted_features, tgt_nodes, dim=0,
                                          dim_size=N, reduce='sum')
            else:
                head_aggregated = self._manual_scatter(weighted_features, tgt_nodes, N)

            aggregated += head_aggregated / self.num_heads

        return aggregated

    def _manual_softmax(self, logits: torch.Tensor, indices: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """手动实现softmax归一化"""
        E, H = logits.shape
        weights = torch.zeros_like(logits)

        for h in range(H):
            for node in range(num_nodes):
                mask = (indices == node)
                if mask.any():
                    node_logits = logits[mask, h]
                    node_weights = F.softmax(node_logits, dim=0)
                    weights[mask, h] = node_weights

        return weights

    def _manual_scatter(self, features: torch.Tensor, indices: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """手动实现scatter聚合"""
        E, D = features.shape
        result = torch.zeros(num_nodes, D, device=features.device)

        for node in range(num_nodes):
            mask = (indices == node)
            if mask.any():
                result[node] = features[mask].sum(dim=0)

        return result