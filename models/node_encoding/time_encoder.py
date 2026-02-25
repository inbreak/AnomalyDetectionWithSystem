"""
时间编码器 (完全修正版)
"""

import torch
import torch.nn as nn
import math


class TimeEncoder(nn.Module):
    """时间编码器 - 修正所有数值问题"""

    def __init__(self, hidden_dim: int, max_len: int = 1000):
        super(TimeEncoder, self).__init__()

        self.hidden_dim = hidden_dim
        self.max_len = max_len

        # 固定位置编码
        self.register_buffer('pe', self._create_positional_encoding())

        # 连续时间编码
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.Tanh()
        )

        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )

    def _create_positional_encoding(self) -> torch.Tensor:
        """创建位置编码"""
        pe = torch.zeros(self.max_len, self.hidden_dim)
        position = torch.arange(0, self.max_len, dtype=torch.float).unsqueeze(1)

        div_term = torch.exp(torch.arange(0, self.hidden_dim, 2).float() *
                             -(math.log(10000.0) / self.hidden_dim))

        pe[:, 0::2] = torch.sin(position * div_term)
        if self.hidden_dim % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        return pe

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            timestamps: [T] 时间戳
        Returns:
            time_embeddings: [T, hidden_dim] 时间编码
        """

        seq_len = timestamps.size(0)
        device = timestamps.device

        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} > max_len {self.max_len}")

        # 位置编码
        pos_encoding = self.pe[:seq_len].to(device)

        # 连续时间编码
        if len(timestamps) > 1:
            # 归一化时间戳
            min_time, max_time = timestamps.min(), timestamps.max()
            if max_time > min_time:
                normalized_times = (timestamps - min_time) / (max_time - min_time)
            else:
                normalized_times = torch.zeros_like(timestamps)
        else:
            normalized_times = torch.zeros_like(timestamps)

        time_features = normalized_times.unsqueeze(-1)  # [T, 1]
        continuous_encoding = self.time_mlp(time_features)  # [T, hidden_dim]

        # 融合编码
        combined = torch.cat([pos_encoding, continuous_encoding], dim=-1)  # [T, 2*hidden_dim]
        time_embeddings = self.fusion(combined)  # [T, hidden_dim]

        return time_embeddings