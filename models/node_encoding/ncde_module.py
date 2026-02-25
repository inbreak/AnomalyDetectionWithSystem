"""
NCDE模块 (完全修正版)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings

# 处理torchdiffeq依赖
try:
    from torchdiffeq import odeint_adjoint as odeint

    HAS_TORCHDIFFEQ = True
except ImportError:
    HAS_TORCHDIFFEQ = False
    print("Warning: torchdiffeq not found, using fallback implementation")


class NCDEModule(nn.Module):
    """NCDE模块 - 完全修正版，包含回退实现"""

    def __init__(self, hidden_dim: int, ode_hidden_dim: int = 64):
        super(NCDEModule, self).__init__()

        self.hidden_dim = hidden_dim
        self.ode_hidden_dim = ode_hidden_dim
        self.use_ode = HAS_TORCHDIFFEQ

        # 控制网络
        self.control_net = nn.Sequential(
            nn.Linear(hidden_dim, ode_hidden_dim),
            nn.Tanh(),
            nn.LayerNorm(ode_hidden_dim)
        )

        # 向量场网络
        self.vector_field = VectorFieldNet(hidden_dim, ode_hidden_dim)

        # 初始状态网络
        self.initial_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )

        # RNN回退方案
        self.rnn_fallback = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )

    def forward(self, node_embeddings: torch.Tensor, timestamps: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            node_embeddings: [B, T, N, D] 节点嵌入
            timestamps: [T] 时间戳
        """

        B, T, N, D = node_embeddings.shape

        if T < 2:
            return node_embeddings

        if self.use_ode:
            return self._ode_evolution(node_embeddings, timestamps)
        else:
            return self._rnn_evolution(node_embeddings)

    def _ode_evolution(self, embeddings: torch.Tensor, timestamps: torch.Tensor) -> torch.Tensor:
        """使用ODE的时间演化"""

        B, T, N, D = embeddings.shape

        # 初始状态
        initial_state = self.initial_net(embeddings[:, 0])  # [B, N, D]
        evolved = torch.zeros_like(embeddings)
        evolved[:, 0] = initial_state

        # 逐步演化
        for t in range(1, T):
            try:
                current_state = evolved[:, t - 1].view(-1, D)  # [B*N, D]

                # 简化的向量场
                def ode_func(t_val, y):
                    # 简单的线性变换，避免复杂计算
                    return self.vector_field.simple_forward(y)

                # 求解ODE
                dt = timestamps[t] - timestamps[t - 1]
                t_span = torch.tensor([0.0, dt.item()], device=embeddings.device)

                solution = odeint(ode_func, current_state, t_span, method='euler')
                next_state = solution[-1].view(B, N, D)

                # 数值稳定性检查
                if torch.isnan(next_state).any() or torch.isinf(next_state).any():
                    next_state = evolved[:, t - 1]  # 使用前一状态

                evolved[:, t] = next_state

            except Exception as e:
                warnings.warn(f"ODE solving failed at step {t}: {e}")
                evolved[:, t] = evolved[:, t - 1]

        return evolved

    def _rnn_evolution(self, embeddings: torch.Tensor) -> torch.Tensor:
        """使用RNN的回退演化方案"""

        B, T, N, D = embeddings.shape

        # 为每个节点单独处理
        evolved = torch.zeros_like(embeddings)

        for n in range(N):
            node_sequence = embeddings[:, :, n, :]  # [B, T, D]

            # 通过LSTM
            lstm_out, _ = self.rnn_fallback(node_sequence)  # [B, T, D]
            evolved[:, :, n, :] = lstm_out

        return evolved


class VectorFieldNet(nn.Module):
    """向量场网络 - 简化版"""

    def __init__(self, hidden_dim: int, ode_hidden_dim: int):
        super(VectorFieldNet, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(hidden_dim, ode_hidden_dim),
            nn.Tanh(),
            nn.Linear(ode_hidden_dim, hidden_dim),
            nn.Tanh()
        )

        self.simple_net = nn.Linear(hidden_dim, hidden_dim)

        # 保守初始化
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=0.1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, y: torch.Tensor, control: torch.Tensor = None) -> torch.Tensor:
        """完整前向传播"""
        return self.net(y)

    def simple_forward(self, y: torch.Tensor) -> torch.Tensor:
        """简化前向传播（用于ODE求解）"""
        return self.simple_net(y) * 0.1  # 小的变化率