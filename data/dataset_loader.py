# data/dataset_loader.py 的修复版本

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
import sys

sys.path.append('..')
from utils.preprocess import DataPreprocessor, create_sliding_windows

logger = logging.getLogger(__name__)


def handle_missing_values(data: pd.DataFrame,
                          timestamps: pd.DatetimeIndex = None,
                          method: str = 'interpolate',
                          window_size: int = 5) -> pd.DataFrame:
    """
    处理缺失值

    Args:
        data: 输入数据
        timestamps: 时间戳索引（用于时间插值）
        method: 处理方法 ('interpolate', 'forward_fill', 'drop')
        window_size: 插值窗口大小

    Returns:
        处理后的数据
    """
    data = data.copy()

    if method == 'interpolate':
        # 如果有时间戳，使用时间插值
        if timestamps is not None and isinstance(timestamps[0], (pd.Timestamp, np.datetime64)):
            data.index = pd.DatetimeIndex(timestamps)
            # 使用时间插值
            data = data.interpolate(method='time', limit=window_size)
        else:
            # 使用线性插值
            data = data.interpolate(method='linear', limit=window_size)
    elif method == 'forward_fill':
        # 前向填充
        data = data.fillna(method='ffill', limit=window_size)
    elif method == 'drop':
        # 删除包含缺失值的行
        data = data.dropna()

    # 对于仍然存在的缺失值，使用列均值填充
    data = data.fillna(data.mean())

    # 重置索引
    data = data.reset_index(drop=True)

    return data


class SWaTDataset(Dataset):
    """SWaT数据集类 - 支持CSV文件"""

    def __init__(self,
                 data_path: str,
                 mode: str = 'train',
                 window_size: int = 100,
                 stride: int = 1,
                 scaling_method: str = 'standard'):
        """
        Args:
            data_path: 数据文件路径（支持.csv和.xlsx）
            mode: 'train', 'val', or 'test'
            window_size: 滑动窗口大小
            stride: 滑动步长
            scaling_method: 标准化方法
        """
        self.data_path = data_path
        self.mode = mode
        self.window_size = window_size
        self.stride = stride

        # 加载和处理数据
        self.data, self.timestamps, self.labels, self.node_types, self.feature_names = self._load_and_process_data()

        # 识别连续和离散特征
        self.continuous_features = []
        self.discrete_features = []

        for i, col in enumerate(self.feature_names):
            if self.node_types[i] == 0:
                self.continuous_features.append(col)
            else:
                self.discrete_features.append(col)

        # 创建预处理器
        self.preprocessor = DataPreprocessor(
            continuous_cols=self.continuous_features,
            discrete_cols=self.discrete_features,
            scaling_method=scaling_method
        )

        # 准备数据
        self._prepare_data()

    def _load_and_process_data(self) -> Tuple:
        """加载并处理SWaT数据"""
        logger.info(f"Loading SWaT data from {self.data_path}")

        # 读取数据
        if self.data_path.endswith('.csv'):
            # 尝试不同的编码
            encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252', 'gbk']
            df = None

            for encoding in encodings:
                try:
                    df = pd.read_csv(self.data_path, encoding=encoding)
                    logger.info(f"Successfully read CSV with encoding: {encoding}")
                    break
                except UnicodeDecodeError:
                    continue
                except Exception as e:
                    logger.debug(f"Failed with encoding {encoding}: {e}")
                    continue

            if df is None:
                # 最后尝试忽略错误
                try:
                    df = pd.read_csv(self.data_path, encoding='utf-8', errors='ignore')
                    logger.warning("Loaded CSV with errors ignored")
                except:
                    raise ValueError(f"Unable to read CSV file: {self.data_path}")
        else:
            df = pd.read_excel(self.data_path)

        logger.info(f"Loaded data shape: {df.shape}")
        logger.info(f"Columns: {list(df.columns)[:10]}...")  # 显示前10列

        # 解析时间戳
        timestamp_cols = ['t_stamp', 'Timestamp', 'timestamp', 'DateTime', 'datetime', 'Time', 'time']
        timestamps = None

        for col in timestamp_cols:
            if col in df.columns:
                try:
                    timestamps = pd.to_datetime(df[col])
                    logger.info(f"Found timestamp column: {col}")
                    break
                except Exception as e:
                    logger.warning(f"Failed to parse {col} as datetime: {e}")
                    continue

        if timestamps is None:
            # 如果没有时间戳，创建等间隔时间戳（1秒间隔）
            logger.warning("No timestamp column found, creating artificial timestamps")
            timestamps = pd.date_range(start='2015-12-22', periods=len(df), freq='1S')

        # 提取标签
        label_cols = ['Normal/Attack', 'Label', 'label', 'Attack', 'attack', 'anomaly']
        labels = None

        for col in label_cols:
            if col in df.columns:
                if df[col].dtype == 'object':
                    # 字符串标签
                    labels = (df[col].str.lower().isin(['attack', 'abnormal', '1', 'true'])).astype(int).values
                else:
                    # 数值标签
                    labels = (df[col] > 0).astype(int).values
                logger.info(f"Found label column: {col}")
                break

        if labels is None:
            logger.warning("No label column found, assuming all normal")
            labels = np.zeros(len(df))

        # 自动识别特征列（排除时间戳和标签列）
        exclude_cols = timestamp_cols + label_cols + ['index', 'Index']
        feature_cols = []

        for col in df.columns:
            if col not in exclude_cols:
                # 检查是否为数值类型或可以转换为数值
                try:
                    # 尝试将列转换为数值
                    pd.to_numeric(df[col], errors='coerce')
                    # 检查非空值比例
                    non_null_ratio = df[col].notna().sum() / len(df[col])
                    if non_null_ratio > 0.5:  # 至少50%的数据是有效的
                        feature_cols.append(col)
                    else:
                        logger.warning(f"Skipping column {col} due to too many null values")
                except:
                    logger.warning(f"Skipping non-numeric column: {col}")

        logger.info(f"Using {len(feature_cols)} feature columns")

        # 选择特征数据
        data = df[feature_cols].copy()

        # 将所有列转换为数值类型
        for col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce')

        # 处理缺失值
        missing_before = data.isnull().sum().sum()
        data = handle_missing_values(data, timestamps=timestamps, method='interpolate')
        missing_after = data.isnull().sum().sum()

        if missing_before > 0:
            logger.info(f"Handled {missing_before - missing_after} missing values")

        # 自动识别节点类型（基于数据分布和列名）
        node_types = []

        # SWaT特征的已知模式
        continuous_patterns = ['LIT', 'FIT', 'AIT', 'DPIT', 'PIT', '.Pv', '.Cv', '.Mv']
        discrete_patterns = ['MV', '.Status', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'STATE', '.Alarm']

        for col in feature_cols:
            # 首先基于列名模式判断
            is_continuous = any(pattern in col for pattern in continuous_patterns)
            is_discrete = any(pattern in col for pattern in discrete_patterns)

            if is_continuous and not is_discrete:
                node_types.append(0)  # 连续
            elif is_discrete and not is_continuous:
                node_types.append(1)  # 离散
            else:
                # 基于数据分布判断
                col_data = data[col]
                unique_ratio = len(col_data.unique()) / len(col_data)

                # 如果唯一值比例很低，或者只有少数几个值，认为是离散变量
                if unique_ratio < 0.05 or len(col_data.unique()) <= 10:
                    node_types.append(1)  # 离散
                else:
                    node_types.append(0)  # 连续

        continuous_count = sum(1 for t in node_types if t == 0)
        discrete_count = sum(1 for t in node_types if t == 1)
        logger.info(f"Identified {continuous_count} continuous and {discrete_count} discrete features")

        return data, timestamps.values, labels, node_types, feature_cols

    def _prepare_data(self):
        """准备训练/验证/测试数据"""
        # 数据集划分比例
        train_ratio = 0.6
        val_ratio = 0.2

        n_samples = len(self.data)
        train_end = int(n_samples * train_ratio)
        val_end = int(n_samples * (train_ratio + val_ratio))

        # 根据模式选择数据段
        if self.mode == 'train':
            data_segment = self.data.iloc[:train_end]
            timestamps_segment = self.timestamps[:train_end]
            labels_segment = self.labels[:train_end]

            # 在训练集上拟合预处理器
            self.preprocessor.fit(data_segment)
        elif self.mode == 'val':
            data_segment = self.data.iloc[train_end:val_end]
            timestamps_segment = self.timestamps[train_end:val_end]
            labels_segment = self.labels[train_end:val_end]

            # 使用训练集的参数
            train_data = self.data.iloc[:train_end]
            self.preprocessor.fit(train_data)
        else:  # test
            data_segment = self.data.iloc[val_end:]
            timestamps_segment = self.timestamps[val_end:]
            labels_segment = self.labels[val_end:]

            # 使用训练集的参数
            train_data = self.data.iloc[:train_end]
            self.preprocessor.fit(train_data)

        # 转换数据
        processed_data = self.preprocessor.transform(data_segment)

        # 创建滑动窗口
        self.windows, self.window_timestamps, self.window_labels = create_sliding_windows(
            processed_data,
            timestamps_segment,
            self.window_size,
            self.stride,
            labels_segment
        )

        logger.info(f"Prepared {len(self.windows)} windows for {self.mode} set")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict:
        """返回一个样本"""
        # 获取窗口数据
        window_data = self.windows[idx]  # [window_size, num_features]
        window_timestamps = self.window_timestamps[idx]
        window_label = self.window_labels[idx] if self.window_labels is not None else 0

        # 转换为PyTorch张量
        data_tensor = torch.FloatTensor(window_data)

        # 为图构建准备多变量格式 [num_variables, time_steps, features]
        multivariate_data = data_tensor.T.unsqueeze(-1)  # [num_features, window_size, 1]

        # 将时间戳转换为相对时间（秒）
        if isinstance(window_timestamps[0], (np.datetime64, pd.Timestamp)):
            base_time = pd.Timestamp(window_timestamps[0])
            relative_timestamps = [
                (pd.Timestamp(t) - base_time).total_seconds()
                for t in window_timestamps
            ]
        else:
            relative_timestamps = list(range(len(window_timestamps)))

        sample = {
            'data': data_tensor,
            'timestamps': relative_timestamps,
            'node_types': self.node_types,  # 这是完整的node_types列表，不是tensor
            'label': window_label,
            'multivariate_data': multivariate_data,
            'feature_names': self.feature_names
        }

        return sample


def get_swat_dataloader(data_path: str = None,
                        data_dir: str = None,
                        batch_size: int = 32,
                        window_size: int = 100,
                        stride: int = 10,
                        num_workers: int = 4) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    获取SWaT数据加载器

    Args:
        data_path: 数据文件完整路径（优先使用）
        data_dir: 数据目录路径（当data_path为None时使用）
        batch_size: 批次大小
        window_size: 窗口大小
        stride: 滑动步长
        num_workers: 数据加载线程数

    Returns:
        train_loader, val_loader, test_loader
    """
    # 确定数据文件路径
    if data_path is None:
        if data_dir is None:
            raise ValueError("Either data_path or data_dir must be provided")

        # 尝试查找CSV或Excel文件
        possible_files = [
            'SWaT_Dataset.xlsx',
            'SWaT_Dataset_Attack_v0.xlsx',
        ]

        for filename in possible_files:
            full_path = os.path.join(data_dir, filename)
            if os.path.exists(full_path):
                data_path = full_path
                logger.info(f"Found data file: {filename}")
                break

        if data_path is None:
            raise FileNotFoundError(f"No SWaT data file found in {data_dir}")

    # 创建数据集
    train_dataset = SWaTDataset(data_path, mode='train',
                                window_size=window_size, stride=stride)
    val_dataset = SWaTDataset(data_path, mode='val',
                              window_size=window_size, stride=stride)
    test_dataset = SWaTDataset(data_path, mode='test',
                               window_size=window_size, stride=stride)

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers,
                            pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers,
                             pin_memory=True)

    # 打印数据集信息
    logger.info(f"\n=== Dataset Information ===")
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Val samples: {len(val_dataset)}")
    logger.info(f"Test samples: {len(test_dataset)}")
    logger.info(f"Number of features: {len(train_dataset.feature_names)}")
    logger.info(f"Window size: {window_size}")
    logger.info(f"Stride: {stride}")

    return train_loader, val_loader, test_loader


# 测试代码
if __name__ == "__main__":
    # 设置日志
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # 测试CSV文件加载
    train_loader, val_loader, test_loader = get_swat_dataloader(
        data_path='../data/raw/SWaT_Dataset.xlsx',  # 根据实际路径修改
        batch_size=4,
        window_size=50,
        stride=10,
        num_workers=0  # 调试时设为0
    )

    # 测试一个批次
    for batch in train_loader:
        print("\n=== Batch Information ===")
        print("Batch keys:", batch.keys())
        print("Data shape:", batch['data'].shape)
        print("Multivariate data shape:", batch['multivariate_data'].shape)
        print("Timestamps length:", len(batch['timestamps'][0]))
        print("Number of features:", len(batch['feature_names'][0]))
        # 修正：显示第一个样本的前5个特征名
        print("First 5 features:", batch['feature_names'][0][:5])
        print("Node types (first 10):", batch['node_types'][0][:10])
        print("Labels:", batch['label'])
        break