"""
统一数据加载器 - 支持你描述的数据集结构
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Union
import os
import pathlib
import warnings
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class UnifiedDataLoader:
    """统一数据加载器 - 适配论文复现的数据集结构"""

    def __init__(self, config: Dict):
        self.config = config
        self.data_dir = pathlib.Path(config.get('data_dir', './data/datasets'))

    def load_swat_data(self, data_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        加载SWAT数据集 - 适配你的CSV格式
        """
        swat_dir = pathlib.Path(data_dir) / 'swat'
        
        # 查找训练和测试文件
        train_files = ['SWaT_Dataset_Normal_v1.csv', 'SWAT_train.csv', 'swat_train.csv']
        test_files = ['SWaT_Dataset_Attack_v0.csv', 'SWAT_test.csv', 'swat_test.csv']
        
        train_file = None
        test_file = None
        
        for filename in train_files:
            if (swat_dir / filename).exists():
                train_file = swat_dir / filename
                break
                
        for filename in test_files:
            if (swat_dir / filename).exists():
                test_file = swat_dir / filename
                break
                
        if train_file is None or test_file is None:
            raise FileNotFoundError(f"SWAT data files not found in {swat_dir}")
            
        print(f"Loading SWAT data:")
        print(f"  Train: {train_file}")
        print(f"  Test: {test_file}")
        
        # 加载训练数据
        train_df = pd.read_csv(train_file)
        train_data, train_labels = self._process_swat_dataframe(train_df, is_train=True)
        
        # 加载测试数据
        test_df = pd.read_csv(test_file)
        test_data, test_labels = self._process_swat_dataframe(test_df, is_train=False)
        
        return train_data, train_labels, test_data, test_labels

    def load_wadi_data(self, data_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        加载WADI数据集 - 适配你的CSV格式
        """
        wadi_dir = pathlib.Path(data_dir) / 'wadi'
        
        # 查找训练和测试文件
        train_files = ['WADI_14days_new.csv', 'WADI_train.csv', 'wadi_train.csv']
        test_files = ['WADI_attackdataLABLE.csv', 'WADI_test.csv', 'wadi_test.csv']
        
        train_file = None
        test_file = None
        
        for filename in train_files:
            if (wadi_dir / filename).exists():
                train_file = wadi_dir / filename
                break
                
        for filename in test_files:
            if (wadi_dir / filename).exists():
                test_file = wadi_dir / filename
                break
                
        if train_file is None or test_file is None:
            raise FileNotFoundError(f"WADI data files not found in {wadi_dir}")
            
        print(f"Loading WADI data:")
        print(f"  Train: {train_file}")
        print(f"  Test: {test_file}")
        
        # 加载训练数据
        train_df = pd.read_csv(train_file, low_memory=False)
        train_data, train_labels = self._process_wadi_dataframe(train_df, is_train=True)
        
        # 加载测试数据 - WADI攻击数据第一行是索引，需要跳过
        test_df = pd.read_csv(test_file, skiprows=1, low_memory=False)
        test_data, test_labels = self._process_wadi_dataframe(test_df, is_train=False)
        
        return train_data, train_labels, test_data, test_labels

    def load_icad_data(self, data_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        加载ICAD数据集 - 适配你的train.csv/test.csv结构
        """
        icad_dir = pathlib.Path(data_dir) / 'icad'
        
        train_file = icad_dir / 'train.csv'
        test_file = icad_dir / 'test.csv'
        
        # 如果没有分割文件，查找单个文件进行分割
        if not train_file.exists() or not test_file.exists():
            single_files = ['dataSet.csv', 'icad.csv', 'data.csv']
            single_file = None
            
            for filename in single_files:
                if (icad_dir / filename).exists():
                    single_file = icad_dir / filename
                    break
                    
            if single_file is None:
                raise FileNotFoundError(f"ICAD data files not found in {icad_dir}")
                
            print(f"Found single ICAD file: {single_file}, splitting into train/test...")
            return self._split_icad_data(single_file)
        
        print(f"Loading ICAD data:")
        print(f"  Train: {train_file}")
        print(f"  Test: {test_file}")
        
        # 加载预分割的数据
        train_df = pd.read_csv(train_file)
        test_df = pd.read_csv(test_file)
        
        train_data, train_labels = self._process_icad_dataframe(train_df)
        test_data, test_labels = self._process_icad_dataframe(test_df)
        
        return train_data, train_labels, test_data, test_labels

    def _process_swat_dataframe(self, df: pd.DataFrame, is_train: bool) -> Tuple[np.ndarray, np.ndarray]:
        """处理SWAT数据框"""
        # 移除时间戳列
        timestamp_cols = ['Timestamp', 'timestamp', 'DateTime', 'datetime', 'Time', 'time']
        for col in timestamp_cols:
            if col in df.columns:
                df = df.drop(col, axis=1)
                
        # 处理标签列
        label_cols = ['Normal/Attack', 'Label', 'label', 'Attack', 'attack', 'anomaly', 
                      'Attack LABLE (1:No Attack, -1:Attack)', '"Attack LABLE (1:No Attack, -1:Attack)"']
        labels = None
        
        for col in label_cols:
            if col in df.columns:
                if df[col].dtype == 'object':
                    # 字符串标签转换
                    labels = (df[col].str.lower().isin(['attack', 'abnormal', '1', 'true', '-1'])).astype(int).values
                else:
                    # 数值标签：-1表示攻击，转换为1
                    labels = (df[col] < 0).astype(int).values
                df = df.drop(col, axis=1)
                break
                
        if labels is None:
            # 训练集默认全为正常，测试集需要标签
            if is_train:
                labels = np.zeros(len(df))
            else:
                raise ValueError("Test set must have labels")
                
        # 转换特征数据
        data = df.select_dtypes(include=[np.number]).values.astype(np.float32)
        
        # 处理缺失值
        data = self._handle_missing_values(data)
        
        return data, labels.astype(np.float32)

    def _process_wadi_dataframe(self, df: pd.DataFrame, is_train: bool) -> Tuple[np.ndarray, np.ndarray]:
        """处理WADI数据框"""
        # 类似SWAT的处理逻辑
        return self._process_swat_dataframe(df, is_train)

    def _process_icad_dataframe(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """处理ICAD数据框"""
        # 移除时间戳列
        timestamp_cols = ['Date', 'date', 'DateTime', 'datetime', 'Time', 'time']
        for col in timestamp_cols:
            if col in df.columns:
                df = df.drop(col, axis=1)
                
        # 处理标签列
        label_cols = ['label', 'anomaly', 'Label', 'Anomaly']
        labels = None
        
        for col in label_cols:
            if col in df.columns:
                labels = df[col].values.astype(np.float32)
                df = df.drop(col, axis=1)
                break
                
        if labels is None:
            # 如果没有标签，创建全零标签（正常数据）
            labels = np.zeros(len(df))
            
        # 转换特征数据
        data = df.select_dtypes(include=[np.number]).values.astype(np.float32)
        
        # 处理缺失值
        data = self._handle_missing_values(data)
        
        return data, labels.astype(np.float32)

    def _split_icad_data(self, file_path: pathlib.Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """分割ICAD单文件为训练/测试集"""
        df = pd.read_csv(file_path)
        
        # 按时间顺序分割（70%训练，30%测试）
        split_idx = int(len(df) * 0.7)
        
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]
        
        train_data, train_labels = self._process_icad_dataframe(train_df)
        test_data, test_labels = self._process_icad_dataframe(test_df)
        
        return train_data, train_labels, test_data, test_labels

    def _handle_missing_values(self, data: np.ndarray) -> np.ndarray:
        """处理缺失值"""
        if np.any(np.isnan(data)):
            print("⚠️  Found missing values, filling with column means...")
            for col in range(data.shape[1]):
                col_data = data[:, col]
                if np.any(np.isnan(col_data)):
                    col_mean = np.nanmean(col_data)
                    if np.isnan(col_mean):
                        col_mean = 0.0
                    data[np.isnan(col_data), col] = col_mean
        return data

    def load_dataset(self, dataset_name: str, **kwargs) -> Dict:
        """统一数据加载接口"""
        dataset_name = dataset_name.upper()
        data_dir = kwargs.get('data_dir', str(self.data_dir))
        
        if dataset_name == 'SWAT':
            train_data, train_labels, test_data, test_labels = self.load_swat_data(data_dir)
            return {
                'dataset_type': 'split',
                'train_data': train_data,
                'train_labels': train_labels,
                'test_data': test_data,
                'test_labels': test_labels,
                'feature_names': [f'feature_{i}' for i in range(train_data.shape[1])]
            }
            
        elif dataset_name == 'WADI':
            train_data, train_labels, test_data, test_labels = self.load_wadi_data(data_dir)
            return {
                'dataset_type': 'split',
                'train_data': train_data,
                'train_labels': train_labels,
                'test_data': test_data,
                'test_labels': test_labels,
                'feature_names': [f'feature_{i}' for i in range(train_data.shape[1])]
            }
            
        elif dataset_name == 'ICAD':
            train_data, train_labels, test_data, test_labels = self.load_icad_data(data_dir)
            return {
                'dataset_type': 'split',
                'train_data': train_data,
                'train_labels': train_labels,
                'test_data': test_data,
                'test_labels': test_labels,
                'feature_names': [f'feature_{i}' for i in range(train_data.shape[1])]
            }
            
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")