"""
自适应阈值策略 (完全修正版)
"""

import torch
import torch.nn as nn
import numpy as np
import warnings

try:
    from sklearn.neighbors import KernelDensity
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("Warning: sklearn not found, using simple threshold strategy")


class AdaptiveThresholdStrategy(nn.Module):
    """自适应阈值策略 - 完全修正版"""

    def __init__(self, method: str = 'percentile', percentile: float = 95):
        super(AdaptiveThresholdStrategy, self).__init__()

        self.method = method
        self.percentile = percentile

    def compute_threshold(self, anomaly_scores: torch.Tensor) -> float:
        """
        计算阈值

        Args:
            anomaly_scores: [B, T, N] 异常分数
        Returns:
            threshold: float 阈值
        """

        # 展平并转换为numpy
        flat_scores = anomaly_scores.flatten().cpu().numpy()

        # 移除非有限值
        finite_mask = np.isfinite(flat_scores)
        if not finite_mask.any():
            warnings.warn("All scores are non-finite, using default threshold")
            return 0.5

        finite_scores = flat_scores[finite_mask]

        if self.method == 'percentile':
            return float(np.percentile(finite_scores, self.percentile))
        elif self.method == 'std':
            mean_score = np.mean(finite_scores)
            std_score = np.std(finite_scores)
            return float(mean_score + 2 * std_score)
        elif self.method == 'kde' and HAS_SKLEARN:
            try:
                return self._kde_threshold(finite_scores)
            except Exception:
                warnings.warn("KDE failed, falling back to percentile")
                return float(np.percentile(finite_scores, self.percentile))
        else:
            return float(np.percentile(finite_scores, self.percentile))

    def _kde_threshold(self, scores: np.ndarray) -> float:
        """使用KDE计算阈值"""
        kde = KernelDensity(bandwidth=0.1)
        kde.fit(scores.reshape(-1, 1))

        # 在分数范围内评估KDE
        score_range = np.linspace(scores.min(), scores.max(), 100)
        kde_values = np.exp(kde.score_samples(score_range.reshape(-1, 1)))

        # 找到密度最低的点作为阈值
        min_density_idx = np.argmin(kde_values)
        return float(score_range[min_density_idx])