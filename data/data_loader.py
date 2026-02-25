"""
数据加载器 - 负责从不同数据源加载原始数据
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Union
import os
import pathlib
import warnings


class THeGraLDataset(Dataset):
    """
    THeGraL-AD数据集类
    """

    def __init__(self, windows: List[Dict]):
        self.windows = windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        return self.windows[idx]


class THeGraLDataLoader:
    """
    THeGraL-AD数据加载器
    """

    def __init__(self, config: Dict):
        self.config = config
        self.data_dir = pathlib.Path(config.get('data_dir', './data/datasets'))

    def load_icad_data(self, file_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        加载ICAD数据集
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Data file not found: {file_path}")

        try:
            df = pd.read_csv(file_path)
        except Exception as e:
            raise ValueError(f"Error reading CSV file: {e}")

        if df.empty:
            raise ValueError("Data file is empty")

        # 移除日期列
        date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
        if date_cols:
            df = df.drop(date_cols, axis=1)

        # 检查标签列
        label_cols = [col for col in df.columns if 'label' in col.lower() or 'anomaly' in col.lower()]

        if label_cols:
            labels = df[label_cols[0]].values
            data = df.drop(label_cols, axis=1).values
        else:
            # 无标签数据，创建伪标签用于无监督学习
            data = df.values
            labels = np.zeros(len(data))

        # 检查数据有效性
        if data.shape[0] == 0 or data.shape[1] == 0:
            raise ValueError("Invalid data dimensions")

        # 处理非数值数据
        try:
            data = data.astype(np.float32)
            labels = labels.astype(np.float32)
        except ValueError as e:
            raise ValueError(f"Data contains non-numeric values: {e}")

        return data, labels

    def load_swat_data(self, data_dir: str, learning_method: str = 'self-supervised') -> Tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        加载SWAT数据集
        """
        data_path = os.path.join(data_dir, 'SWAT_N')

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"SWAT data directory not found: {data_path}")

        # 根据学习方法选择训练数据
        if learning_method == 'unsupervised':
            train_file = os.path.join(data_path, 'SWAT_train.npy')
        else:
            train_file = os.path.join(data_path, 'SWAT_train_mix.npy')

        required_files = [
            train_file,
            os.path.join(data_path, 'SWAT_train_label_mix.npy'),
            os.path.join(data_path, 'SWAT_test.npy'),
            os.path.join(data_path, 'SWAT_test_label.npy')
        ]

        # 检查文件存在性
        for file_path in required_files:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Required file not found: {file_path}")

        try:
            train_data = np.load(train_file)
            train_labels = np.load(os.path.join(data_path, 'SWAT_train_label_mix.npy'))
            test_data = np.load(os.path.join(data_path, 'SWAT_test.npy'))
            test_labels = np.load(os.path.join(data_path, 'SWAT_test_label.npy'))
        except Exception as e:
            raise ValueError(f"Error loading SWAT data: {e}")

        # 确保标签长度匹配
        min_len = min(train_data.shape[0], train_labels.shape[0])
        train_data = train_data[:min_len]
        train_labels = train_labels[:min_len]

        return (train_data.astype(np.float32), train_labels.astype(np.float32),
                test_data.astype(np.float32), test_labels.astype(np.float32))

    def load_wadi_data(self, data_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        加载WADI数据集
        """
        data_path = os.path.join(data_dir, 'WADI_N')

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"WADI data directory not found: {data_path}")

        required_files = [
            os.path.join(data_path, 'WADI_train.npy'),
            os.path.join(data_path, 'WADI_train_label.npy'),
            os.path.join(data_path, 'WADI_test.npy'),
            os.path.join(data_path, 'WADI_test_label.npy')
        ]

        # 检查文件存在性
        for file_path in required_files:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Required file not found: {file_path}")

        try:
            train_data = np.load(required_files[0])
            train_labels = np.load(required_files[1])
            test_data = np.load(required_files[2])
            test_labels = np.load(required_files[3])
        except Exception as e:
            raise ValueError(f"Error loading WADI data: {e}")

        return (train_data.astype(np.float32), train_labels.astype(np.float32),
                test_data.astype(np.float32), test_labels.astype(np.float32))

    def load_dataset(self, dataset_name: str, **kwargs) -> Dict:
        """
        统一数据加载接口
        """
        dataset_name = dataset_name.upper()

        if dataset_name == 'ICAD':
            file_path = kwargs.get('file_path') or os.path.join(self.data_dir, 'icad', 'dataSet.csv')
            data, labels = self.load_icad_data(file_path)
            return {
                'dataset_type': 'single',
                'data': data,
                'labels': labels,
                'train_data': None,
                'train_labels': None,
                'test_data': None,
                'test_labels': None
            }

        elif dataset_name == 'SWAT':
            data_dir = kwargs.get('data_dir') or str(self.data_dir / 'swat')
            learning_method = kwargs.get('learning_method', 'self-supervised')
            train_data, train_labels, test_data, test_labels = self.load_swat_data(data_dir, learning_method)
            return {
                'dataset_type': 'split',
                'data': None,
                'labels': None,
                'train_data': train_data,
                'train_labels': train_labels,
                'test_data': test_data,
                'test_labels': test_labels
            }

        elif dataset_name == 'WADI':
            data_dir = kwargs.get('data_dir') or str(self.data_dir / 'wadi')
            train_data, train_labels, test_data, test_labels = self.load_wadi_data(data_dir)
            return {
                'dataset_type': 'split',
                'data': None,
                'labels': None,
                'train_data': train_data,
                'train_labels': train_labels,
                'test_data': test_data,
                'test_labels': test_labels
            }

        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}. Supported: ICAD, SWAT, WADI")

    def create_data_loaders(self, train_windows: List[Dict],
                            val_windows: List[Dict],
                            test_windows: List[Dict],
                            batch_size: int = 32,
                            num_workers: int = 0) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        创建PyTorch数据加载器
        """

        def collate_fn(batch):
            """自定义批处理函数"""
            if len(batch) == 1:
                return batch[0]

            # 简单返回批次，让模型处理不同大小的图
            return batch

        train_dataset = THeGraLDataset(train_windows)
        val_dataset = THeGraLDataset(val_windows)
        test_dataset = THeGraLDataset(test_windows)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn
        )

        return train_loader, val_loader, test_loader