"""
工业链异常注入器 - 完整实现
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import random


class IndustrialAnomalyInjector:
    """工业链异常注入器"""

    def __init__(self, config: Dict):
        self.config = config
        self.anomaly_ratio = config.get('anomaly_ratio', 0.06)
        self.anomaly_types = ['cost_spike', 'efficiency_drop', 'supply_disruption', 'quality_issue']

        # 工业链特征映射
        self.feature_mapping = self._build_feature_mapping()

    def _build_feature_mapping(self) -> Dict:
        """构建特征映射关系"""
        return {
            'cost_features': [0, 1, 49],  # DeliveryCostIncreaseRate, CustomsCostIncreaseRate, StorageCostRatio
            'efficiency_features': [2, 3, 27, 28, 29, 31, 51],  # 各种效率指标
            'supply_features': [4, 5, 6, 9, 12, 13, 14, 15],  # 供应链相关
            'quality_features': [10, 11, 29, 30],  # 质量相关
            'satisfaction_features': [19, 40, 52],  # 客户满意度
            'error_features': [21, 22, 23, 24],  # 错误和违规
            'coverage_features': [6, 9, 15, 53],  # 各种覆盖率
            'response_features': [14, 33],  # 响应时间
        }

    def inject_cost_spike_anomaly(self, data: np.ndarray, indices: List[int]) -> np.ndarray:
        """注入成本激增异常"""
        data_copy = data.copy()
        mapping = self.feature_mapping

        for idx in indices:
            # 成本激增：2-5倍增长
            cost_multiplier = np.random.uniform(2.0, 5.0)
            valid_cost_features = [f for f in mapping['cost_features'] if f < data.shape[1]]
            if valid_cost_features:
                data_copy[idx, valid_cost_features] *= cost_multiplier

            # 连锁反应：效率下降
            efficiency_multiplier = np.random.uniform(0.3, 0.7)
            valid_efficiency_features = [f for f in mapping['efficiency_features'] if f < data.shape[1]]
            if valid_efficiency_features:
                data_copy[idx, valid_efficiency_features] *= efficiency_multiplier

            # 客户满意度下降
            satisfaction_multiplier = np.random.uniform(0.4, 0.8)
            valid_satisfaction_features = [f for f in mapping['satisfaction_features'] if f < data.shape[1]]
            if valid_satisfaction_features:
                data_copy[idx, valid_satisfaction_features] *= satisfaction_multiplier

        return data_copy

    def inject_efficiency_drop_anomaly(self, data: np.ndarray, indices: List[int]) -> np.ndarray:
        """注入效率骤降异常"""
        data_copy = data.copy()
        mapping = self.feature_mapping

        for idx in indices:
            # 效率大幅下降
            efficiency_multiplier = np.random.uniform(0.1, 0.4)
            valid_efficiency_features = [f for f in mapping['efficiency_features'] if f < data.shape[1]]
            if valid_efficiency_features:
                data_copy[idx, valid_efficiency_features] *= efficiency_multiplier

            # 连锁反应：客户满意度下降
            satisfaction_multiplier = np.random.uniform(0.2, 0.6)
            valid_satisfaction_features = [f for f in mapping['satisfaction_features'] if f < data.shape[1]]
            if valid_satisfaction_features:
                data_copy[idx, valid_satisfaction_features] *= satisfaction_multiplier

            # 响应时间延长
            response_multiplier = np.random.uniform(1.5, 3.0)
            valid_response_features = [f for f in mapping['response_features'] if f < data.shape[1]]
            if valid_response_features:
                data_copy[idx, valid_response_features] *= response_multiplier

        return data_copy

    def inject_supply_disruption_anomaly(self, data: np.ndarray, indices: List[int]) -> np.ndarray:
        """注入供应链中断异常"""
        data_copy = data.copy()
        mapping = self.feature_mapping

        for idx in indices:
            # 风险激增
            if 5 < data.shape[1]:  # ForceMajeureRisk
                data_copy[idx, 5] *= np.random.uniform(3.0, 8.0)

            # 覆盖率大幅下降
            coverage_multiplier = np.random.uniform(0.1, 0.3)
            valid_coverage_features = [f for f in mapping['coverage_features'] if f < data.shape[1]]
            if valid_coverage_features:
                data_copy[idx, valid_coverage_features] *= coverage_multiplier

            # 应急响应时间延长
            if 14 < data.shape[1]:  # EmergencyResponse
                data_copy[idx, 14] *= np.random.uniform(2.0, 5.0)

            # 供应链效率下降
            valid_efficiency_features = [f for f in mapping['efficiency_features'][:3] if f < data.shape[1]]
            if valid_efficiency_features:
                data_copy[idx, valid_efficiency_features] *= np.random.uniform(0.3, 0.6)

        return data_copy

    def inject_quality_issue_anomaly(self, data: np.ndarray, indices: List[int]) -> np.ndarray:
        """注入质量问题异常"""
        data_copy = data.copy()
        mapping = self.feature_mapping

        for idx in indices:
            # 质量指标大幅下降
            quality_multiplier = np.random.uniform(0.2, 0.6)
            valid_quality_features = [f for f in mapping['quality_features'] if f < data.shape[1]]
            if valid_quality_features:
                data_copy[idx, valid_quality_features] *= quality_multiplier

            # 错误率上升
            error_multiplier = np.random.uniform(2.0, 10.0)
            valid_error_features = [f for f in mapping['error_features'] if f < data.shape[1]]
            if valid_error_features:
                data_copy[idx, valid_error_features] *= error_multiplier

            # 客户满意度受影响
            satisfaction_multiplier = np.random.uniform(0.3, 0.7)
            valid_satisfaction_features = [f for f in mapping['satisfaction_features'] if f < data.shape[1]]
            if valid_satisfaction_features:
                data_copy[idx, valid_satisfaction_features] *= satisfaction_multiplier

        return data_copy

    def create_anomaly_patterns(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """创建异常模式"""
        n_samples = len(data)
        n_anomalies = int(n_samples * self.anomaly_ratio)

        if n_anomalies == 0:
            n_anomalies = 1  # 至少一个异常

        print(f"🔧 Creating anomaly patterns:")
        print(f"   Total samples: {n_samples}")
        print(f"   Anomaly ratio: {self.anomaly_ratio:.1%}")
        print(f"   Anomalies to inject: {n_anomalies}")

        # 随机选择异常位置
        np.random.seed(42)  # 确保可重现
        anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
        labels = np.zeros(n_samples)
        labels[anomaly_indices] = 1

        # 按异常类型分组注入
        anomaly_data = data.copy()

        # 分配异常类型
        indices_per_type = np.array_split(anomaly_indices, len(self.anomaly_types))

        print(f"   Anomaly type distribution:")
        for i, anomaly_type in enumerate(self.anomaly_types):
            type_count = len(indices_per_type[i])
            print(f"     {anomaly_type}: {type_count}")

        # 逐类型注入异常
        anomaly_data = self.inject_cost_spike_anomaly(anomaly_data, indices_per_type[0])
        anomaly_data = self.inject_efficiency_drop_anomaly(anomaly_data, indices_per_type[1])
        anomaly_data = self.inject_supply_disruption_anomaly(anomaly_data, indices_per_type[2])
        anomaly_data = self.inject_quality_issue_anomaly(anomaly_data, indices_per_type[3])

        # 确保数值在合理范围内
        for col in range(data.shape[1]):
            col_data = data[:, col]
            anomaly_col_data = anomaly_data[:, col]

            # 计算原始数据的99.9%分位数作为上限
            upper_bound = np.percentile(col_data, 99.9)
            lower_bound = 0

            # 裁剪异常数据
            anomaly_data[:, col] = np.clip(anomaly_col_data, lower_bound, upper_bound)

        # 验证异常注入效果
        self._validate_anomaly_injection(data, anomaly_data, labels)

        return anomaly_data, labels

    def _validate_anomaly_injection(self, original_data: np.ndarray,
                                    anomaly_data: np.ndarray,
                                    labels: np.ndarray):
        """验证异常注入效果"""
        anomaly_indices = np.where(labels == 1)[0]
        normal_indices = np.where(labels == 0)[0]

        if len(anomaly_indices) > 0 and len(normal_indices) > 0:
            # 计算异常样本与正常样本的统计差异
            anomaly_mean = np.mean(anomaly_data[anomaly_indices], axis=0)
            normal_mean = np.mean(anomaly_data[normal_indices], axis=0)

            # 计算相对差异
            relative_diff = np.abs(anomaly_mean - normal_mean) / (normal_mean + 1e-8)
            significant_features = np.sum(relative_diff > 0.1)  # 10%以上差异

            print(f"✅ Anomaly injection validation:")
            print(f"   Features with significant change: {significant_features}/{len(relative_diff)}")
            print(f"   Average relative difference: {np.mean(relative_diff):.3f}")
            print(f"   Max relative difference: {np.max(relative_diff):.3f}")


def prepare_labeled_dataset(csv_path: str, config: Dict) -> Dict:
    """准备带标签的数据集"""

    print(f"📂 Loading dataset from: {csv_path}")

    # 加载原始数据
    try:
        df = pd.read_csv(csv_path)
        print(f"   Original data shape: {df.shape}")
    except Exception as e:
        raise FileNotFoundError(f"Cannot load data from {csv_path}: {e}")

    # 移除日期列
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
    if date_cols:
        print(f"   Removing date columns: {date_cols}")
        df = df.drop(date_cols, axis=1)

    # 移除已存在的标签列
    label_cols = [col for col in df.columns if 'label' in col.lower() or 'anomaly' in col.lower()]
    if label_cols:
        print(f"   Removing existing label columns: {label_cols}")
        df = df.drop(label_cols, axis=1)

    print(f"   Processed data shape: {df.shape}")

    # 转换为numpy数组
    data = df.values.astype(np.float32)

    # 处理NaN值
    if np.any(np.isnan(data)):
        print("⚠️  Found NaN values, filling with column means...")
        for col in range(data.shape[1]):
            col_data = data[:, col]
            if np.any(np.isnan(col_data)):
                col_mean = np.nanmean(col_data)
                data[np.isnan(col_data), col] = col_mean

    # 注入异常
    injector = IndustrialAnomalyInjector(config)
    anomaly_data, labels = injector.create_anomaly_patterns(data)

    print(f"✅ Anomaly injection completed:")
    print(f"   Total samples: {len(data)}")
    print(f"   Anomaly samples: {np.sum(labels)}")
    print(f"   Anomaly ratio: {np.mean(labels):.1%}")

    return {
        'data': anomaly_data,
        'labels': labels,
        'original_data': data,
        'feature_names': df.columns.tolist()
    }