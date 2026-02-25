import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import logging

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """数据预处理工具类"""

    def __init__(self,
                 continuous_cols: List[str],
                 discrete_cols: List[str],
                 scaling_method: str = 'standard'):
        """
        Args:
            continuous_cols: 连续变量列名
            discrete_cols: 离散变量列名
            scaling_method: 标准化方法 ('standard' or 'minmax')
        """
        self.continuous_cols = continuous_cols
        self.discrete_cols = discrete_cols
        self.scaling_method = scaling_method

        if scaling_method == 'standard':
            self.scaler = StandardScaler()
        else:
            self.scaler = MinMaxScaler()

        self.is_fitted = False

    def fit(self, data: pd.DataFrame):
        """拟合标准化参数"""
        if self.continuous_cols:
            continuous_data = data[self.continuous_cols]
            self.scaler.fit(continuous_data)
        self.is_fitted = True

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        """转换数据"""
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")

        processed_data = []

        # 处理连续变量
        if self.continuous_cols:
            continuous_data = data[self.continuous_cols].values
            continuous_scaled = self.scaler.transform(continuous_data)
            processed_data.append(continuous_scaled)

        # 处理离散变量（保持原值或进行one-hot编码）
        if self.discrete_cols:
            discrete_data = data[self.discrete_cols].values
            processed_data.append(discrete_data)

        # 合并所有特征
        if processed_data:
            return np.hstack(processed_data)
        else:
            return np.array([])

    def fit_transform(self, data: pd.DataFrame) -> np.ndarray:
        """拟合并转换数据"""
        self.fit(data)
        return self.transform(data)


def handle_missing_values(data: pd.DataFrame,
                          method: str = 'interpolate',
                          window_size: int = 5) -> pd.DataFrame:
    """
    处理缺失值

    Args:
        data: 输入数据
        method: 处理方法 ('interpolate', 'forward_fill', 'drop')
        window_size: 插值窗口大小

    Returns:
        处理后的数据
    """
    data = data.copy()

    if method == 'interpolate':
        # 时间序列插值
        data = data.interpolate(method='time', limit=window_size)
    elif method == 'forward_fill':
        # 前向填充
        data = data.fillna(method='ffill', limit=window_size)
    elif method == 'drop':
        # 删除包含缺失值的行
        data = data.dropna()

    # 对于仍然存在的缺失值，使用列均值填充
    data = data.fillna(data.mean())

    return data


def create_sliding_windows(data: np.ndarray,
                           timestamps: np.ndarray,
                           window_size: int,
                           stride: int = 1,
                           labels: Optional[np.ndarray] = None) -> Tuple:
    """
    创建滑动窗口

    Args:
        data: 时序数据 [time_steps, features]
        timestamps: 时间戳数组
        window_size: 窗口大小
        stride: 滑动步长
        labels: 异常标签（可选）

    Returns:
        windows: 窗口数据 [num_windows, window_size, features]
        window_timestamps: 每个窗口的时间戳
        window_labels: 每个窗口的标签（如果提供）
    """
    num_samples = len(data)
    num_windows = (num_samples - window_size) // stride + 1

    windows = []
    window_timestamps = []
    window_labels = [] if labels is not None else None

    for i in range(0, num_samples - window_size + 1, stride):
        window = data[i:i + window_size]
        window_ts = timestamps[i:i + window_size]

        windows.append(window)
        window_timestamps.append(window_ts)

        if labels is not None:
            # 如果窗口中有任何异常，则标记整个窗口为异常
            window_label = np.any(labels[i:i + window_size])
            window_labels.append(window_label)

    windows = np.array(windows)
    window_timestamps = np.array(window_timestamps)

    if window_labels is not None:
        window_labels = np.array(window_labels)
        return windows, window_timestamps, window_labels
    else:
        return windows, window_timestamps