"""
增强版异常注入器 - 支持时序传播和数据集分割
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import random


def prepare_enhanced_labeled_dataset(csv_path: str, config: Dict) -> Dict:
    """
    准备增强版带标签数据集 - 支持时序传播和三分割
    """
    print(f"📂 Loading enhanced dataset from: {csv_path}")

    # 加载原始数据
    try:
        df = pd.read_csv(csv_path)
        print(f"   Original data shape: {df.shape}")
    except Exception as e:
        raise FileNotFoundError(f"Cannot load data from {csv_path}: {e}")

    # 移除日期和标签列
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
    label_cols = [col for col in df.columns if 'label' in col.lower() or 'anomaly' in col.lower()]
    
    if date_cols:
        print(f"   Removing date columns: {date_cols}")
        df = df.drop(date_cols, axis=1)
    
    if label_cols:
        print(f"   Removing existing label columns: {label_cols}")
        df = df.drop(label_cols, axis=1)

    print(f"   Processed data shape: {df.shape}")

    # 转换为numpy数组并处理缺失值
    data = df.values.astype(np.float32)
    data = _handle_missing_values(data)

    # 获取配置参数
    train_ratio = config.get('train_ratio', 0.6)
    val_ratio = config.get('val_ratio', 0.2)
    anomaly_ratio = config.get('anomaly_ratio', 0.08)
    contamination_ratio = config.get('contamination_ratio', 0.02)
    temporal_spread = config.get('temporal_spread', 3)
    random_seed = config.get('random_seed', 42)

    # 设置随机种子
    np.random.seed(random_seed)
    random.seed(random_seed)

    # 按时间顺序分割数据集
    n_samples = len(data)
    train_end = int(n_samples * train_ratio)
    val_end = int(n_samples * (train_ratio + val_ratio))

    train_data = data[:train_end].copy()
    val_data = data[train_end:val_end].copy()
    test_data = data[val_end:].copy()

    print(f"📊 Dataset split:")
    print(f"   Train: {len(train_data)} samples ({len(train_data)/n_samples:.1%})")
    print(f"   Val: {len(val_data)} samples ({len(val_data)/n_samples:.1%})")
    print(f"   Test: {len(test_data)} samples ({len(test_data)/n_samples:.1%})")

    # 创建异常注入器
    injector = EnhancedIndustrialAnomalyInjector(config)

    # 为训练集注入少量异常（污染）
    train_data_with_anomalies, train_labels = injector.inject_contamination(
        train_data, contamination_ratio, temporal_spread
    )

    # 为验证集注入异常
    val_data_with_anomalies, val_labels = injector.inject_anomalies(
        val_data, anomaly_ratio, temporal_spread
    )

    # 为测试集注入异常
    test_data_with_anomalies, test_labels = injector.inject_anomalies(
        test_data, anomaly_ratio, temporal_spread
    )

    print(f"✅ Enhanced anomaly injection completed:")
    print(f"   Train anomalies: {np.sum(train_labels)}/{len(train_labels)} ({np.mean(train_labels):.1%})")
    print(f"   Val anomalies: {np.sum(val_labels)}/{len(val_labels)} ({np.mean(val_labels):.1%})")
    print(f"   Test anomalies: {np.sum(test_labels)}/{len(test_labels)} ({np.mean(test_labels):.1%})")

    return {
        'train_data': train_data_with_anomalies,
        'train_labels': train_labels,
        'val_data': val_data_with_anomalies,
        'val_labels': val_labels,
        'test_data': test_data_with_anomalies,
        'test_labels': test_labels,
        'feature_names': df.columns.tolist(),
        'original_data': data
    }


class EnhancedIndustrialAnomalyInjector:
    """增强版工业链异常注入器 - 支持时序传播"""

    def __init__(self, config: Dict):
        self.config = config
        self.anomaly_types = ['cost_spike', 'efficiency_drop', 'supply_disruption', 'quality_issue']
        self.feature_mapping = self._build_feature_mapping()

    def _build_feature_mapping(self) -> Dict:
        """构建特征映射关系"""
        return {
            'cost_features': [0, 1, 49],
            'efficiency_features': [2, 3, 27, 28, 29, 31, 51],
            'supply_features': [4, 5, 6, 9, 12, 13, 14, 15],
            'quality_features': [10, 11, 29, 30],
            'satisfaction_features': [19, 40, 52],
            'error_features': [21, 22, 23, 24],
            'coverage_features': [6, 9, 15, 53],
            'response_features': [14, 33],
        }

    def inject_contamination(self, data: np.ndarray, contamination_ratio: float, 
                           temporal_spread: int) -> Tuple[np.ndarray, np.ndarray]:
        """为训练集注入少量污染异常"""
        n_samples = len(data)
        n_contamination = max(1, int(n_samples * contamination_ratio))
        
        print(f"🔧 Injecting training contamination:")
        print(f"   Contamination ratio: {contamination_ratio:.1%}")
        print(f"   Contamination samples: {n_contamination}")
        
        # 随机选择污染位置（避免聚集）
        contamination_indices = np.random.choice(
            n_samples, n_contamination, replace=False
        )
        
        labels = np.zeros(n_samples)
        data_with_anomalies = data.copy()
        
        # 注入轻微异常（强度较低）
        for idx in contamination_indices:
            anomaly_type = np.random.choice(self.anomaly_types)
            data_with_anomalies = self._inject_mild_anomaly(
                data_with_anomalies, idx, anomaly_type, temporal_spread
            )
            
            # 标记异常时间点及其传播范围
            start_idx = max(0, idx - temporal_spread // 2)
            end_idx = min(n_samples, idx + temporal_spread // 2 + 1)
            labels[start_idx:end_idx] = 1
        
        return data_with_anomalies, labels.astype(np.float32)

    def inject_anomalies(self, data: np.ndarray, anomaly_ratio: float, 
                        temporal_spread: int) -> Tuple[np.ndarray, np.ndarray]:
        """为验证/测试集注入正常强度异常"""
        n_samples = len(data)
        n_anomalies = max(1, int(n_samples * anomaly_ratio))
        
        print(f"🔧 Injecting anomalies:")
        print(f"   Anomaly ratio: {anomaly_ratio:.1%}")
        print(f"   Anomaly samples: {n_anomalies}")
        print(f"   Temporal spread: {temporal_spread}")
        
        # 选择异常中心点
        anomaly_centers = np.random.choice(n_samples, n_anomalies, replace=False)
        
        labels = np.zeros(n_samples)
        data_with_anomalies = data.copy()
        
        # 按类型分组注入异常
        centers_per_type = np.array_split(anomaly_centers, len(self.anomaly_types))
        
        for i, anomaly_type in enumerate(self.anomaly_types):
            type_centers = centers_per_type[i]
            print(f"   {anomaly_type}: {len(type_centers)} centers")
            
            for center_idx in type_centers:
                # 注入异常及其时序传播
                data_with_anomalies = self._inject_anomaly_with_spread(
                    data_with_anomalies, center_idx, anomaly_type, temporal_spread
                )
                
                # 标记异常时间范围
                start_idx = max(0, center_idx - temporal_spread // 2)
                end_idx = min(n_samples, center_idx + temporal_spread // 2 + 1)
                labels[start_idx:end_idx] = 1
        
        return data_with_anomalies, labels.astype(np.float32)

    def _inject_mild_anomaly(self, data: np.ndarray, idx: int, anomaly_type: str, 
                            temporal_spread: int) -> np.ndarray:
        """注入轻微异常（用于训练集污染）"""
        data_copy = data.copy()
        
        # 轻微异常的强度较低
        if anomaly_type == 'cost_spike':
            multiplier = np.random.uniform(1.2, 1.8)  # 较低的成本增长
            features = self.feature_mapping['cost_features']
        elif anomaly_type == 'efficiency_drop':
            multiplier = np.random.uniform(0.6, 0.8)  # 较小的效率下降
            features = self.feature_mapping['efficiency_features']
        elif anomaly_type == 'supply_disruption':
            multiplier = np.random.uniform(1.3, 2.0)  # 较小的供应中断
            features = self.feature_mapping['supply_features']
        else:  # quality_issue
            multiplier = np.random.uniform(0.7, 0.9)  # 较小的质量问题
            features = self.feature_mapping['quality_features']
        
        # 应用轻微异常
        valid_features = [f for f in features if f < data.shape[1]]
        if valid_features:
            if anomaly_type in ['efficiency_drop', 'quality_issue']:
                data_copy[idx, valid_features] *= multiplier
            else:
                data_copy[idx, valid_features] *= multiplier
        
        return data_copy

    def _inject_anomaly_with_spread(self, data: np.ndarray, center_idx: int, 
                                   anomaly_type: str, temporal_spread: int) -> np.ndarray:
        """注入带时序传播的异常"""
        data_copy = data.copy()
        n_samples = data.shape[1]
        
        # 计算传播范围
        start_idx = max(0, center_idx - temporal_spread // 2)
        end_idx = min(len(data), center_idx + temporal_spread // 2 + 1)
        
        # 异常强度随距离衰减
        for t_idx in range(start_idx, end_idx):
            distance = abs(t_idx - center_idx)
            decay_factor = max(0.3, 1.0 - distance / (temporal_spread / 2 + 1))
            
            if anomaly_type == 'cost_spike':
                base_multiplier = np.random.uniform(2.0, 4.0)
                multiplier = 1.0 + (base_multiplier - 1.0) * decay_factor
                features = self.feature_mapping['cost_features']
                
            elif anomaly_type == 'efficiency_drop':
                base_multiplier = np.random.uniform(0.2, 0.5)
                multiplier = 1.0 - (1.0 - base_multiplier) * decay_factor
                features = self.feature_mapping['efficiency_features']
                
            elif anomaly_type == 'supply_disruption':
                base_multiplier = np.random.uniform(2.5, 5.0)
                multiplier = 1.0 + (base_multiplier - 1.0) * decay_factor
                features = self.feature_mapping['supply_features']
                
            else:  # quality_issue
                base_multiplier = np.random.uniform(0.3, 0.6)
                multiplier = 1.0 - (1.0 - base_multiplier) * decay_factor
                features = self.feature_mapping['quality_features']
            
            # 应用异常
            valid_features = [f for f in features if f < n_samples]
            if valid_features:
                data_copy[t_idx, valid_features] *= multiplier
                
                # 连锁反应
                if anomaly_type == 'cost_spike':
                    # 成本上升 -> 满意度下降
                    satisfaction_features = [f for f in self.feature_mapping['satisfaction_features'] if f < n_samples]
                    if satisfaction_features:
                        satisfaction_multiplier = 1.0 - (1.0 - 0.7) * decay_factor
                        data_copy[t_idx, satisfaction_features] *= satisfaction_multiplier
        
        return data_copy


def _handle_missing_values(data: np.ndarray) -> np.ndarray:
    """处理缺失值"""
    if np.any(np.isnan(data)):
        print("⚠️  Found NaN values, filling with column means...")
        for col in range(data.shape[1]):
            col_data = data[:, col]
            if np.any(np.isnan(col_data)):
                col_mean = np.nanmean(col_data)
                if np.isnan(col_mean):
                    col_mean = 0.0
                data[np.isnan(col_data), col] = col_mean
    return data