"""
重构解码器 (完全修正版)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReconstructionDecoder(nn.Module):
    """重构解码器 - 完全修正版"""

    def __init__(self, hidden_dim: int, output_dim: int, num_layers: int = 2):
        super(ReconstructionDecoder, self).__init__()

        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers

        # 构建解码网络
        if num_layers == 1:
            self.decoder = nn.Linear(hidden_dim, output_dim)
        else:
            layers = []
            dims = self._get_layer_dims(hidden_dim, output_dim, num_layers)

            for i in range(len(dims) - 1):
                layers.append(nn.Linear(dims[i], dims[i + 1]))
                if i < len(dims) - 2:  # 不在最后一层添加激活函数
                    layers.append(nn.ReLU())
                    layers.append(nn.Dropout(0.1))

            self.decoder = nn.Sequential(*layers)

        # 初始化权重
        self._init_weights()

    def _get_layer_dims(self, input_dim: int, output_dim: int, num_layers: int) -> list:
        """计算层维度"""
        if num_layers <= 1:
            return [input_dim, output_dim]

        dims = [input_dim]
        step = (input_dim - output_dim) / (num_layers - 1)

        for i in range(1, num_layers):
            dim = int(input_dim - step * i)
            dims.append(max(dim, output_dim))

        dims[-1] = output_dim
        return dims

    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, node_embeddings: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            node_embeddings: [B, T, N, D] 节点嵌入
        Returns:
            reconstructed: [B, T, N, output_dim] 重构特征
        """

        B, T, N, D = node_embeddings.shape

        # 重塑为2D
        flat_embeddings = node_embeddings.view(-1, D)  # [B*T*N, D]

        # 解码
        reconstructed_flat = self.decoder(flat_embeddings)  # [B*T*N, output_dim]

        # 重塑回原始形状
        reconstructed = reconstructed_flat.view(B, T, N, self.output_dim)

        return reconstructed