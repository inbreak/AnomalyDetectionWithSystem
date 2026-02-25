"""
预测解码器 (完全修正版)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PredictionDecoder(nn.Module):
    """预测解码器 - 完全修正版"""

    def __init__(self, hidden_dim: int, output_dim: int, num_layers: int = 2):
        super(PredictionDecoder, self).__init__()

        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # LSTM预测器
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )

        # 输出投影
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, node_embeddings: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            node_embeddings: [B, T, N, D] 节点嵌入
        Returns:
            predictions: [B, T, N, output_dim] 预测结果
        """

        B, T, N, D = node_embeddings.shape

        if T == 0:
            return torch.zeros(B, 0, N, self.output_dim, device=node_embeddings.device)

        # 为每个节点处理时间序列
        predictions = []

        for n in range(N):
            node_sequence = node_embeddings[:, :, n, :]  # [B, T, D]

            # LSTM处理
            lstm_out, _ = self.lstm(node_sequence)  # [B, T, D]

            # 投影到输出维度
            pred_out = self.output_proj(lstm_out)  # [B, T, output_dim]
            predictions.append(pred_out)

        # 堆叠所有节点的预测: [B, T, N, output_dim]
        predictions = torch.stack(predictions, dim=2)

        return predictions