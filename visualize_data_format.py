"""
数据格式可视化脚本 - 展示输入到模型的数据长什么样
"""

import numpy as np
import torch
import sys
import os
from typing import Dict, List

# 添加项目路径
sys.path.append('.')

from data.unified_data_loader import UnifiedDataLoader
from data.preprocessor import THeGraLDataProcessor


def create_sample_data():
    """创建简单的示例数据"""
    print("📊 Creating sample data for visualization...")
    
    # 创建简单的时序数据
    np.random.seed(42)
    n_samples = 50  # 50个时间点
    n_features = 5  # 5个特征
    
    # 生成有趋势的数据
    time_points = np.arange(n_samples)
    data = np.zeros((n_samples, n_features))
    
    for i in range(n_features):
        # 基础趋势 + 噪声
        trend = 0.1 * time_points + np.random.randn(n_samples) * 0.5
        data[:, i] = trend + i * 2  # 每个特征有不同的基线
    
    # 添加一些相关性
    data[:, 1] = data[:, 0] * 0.8 + data[:, 1] * 0.2
    data[:, 2] = data[:, 0] * 0.3 + data[:, 1] * 0.4 + data[:, 2] * 0.3
    
    # 创建标签（前80%正常，后20%异常）
    labels = np.zeros(n_samples)
    labels[int(n_samples * 0.8):] = 1
    
    return data.astype(np.float32), labels.astype(np.float32)


def visualize_raw_data(data: np.ndarray, labels: np.ndarray):
    """可视化原始数据"""
    print("\n" + "="*60)
    print("📈 RAW DATA FORMAT")
    print("="*60)
    
    print(f"🔢 Raw data shape: {data.shape}")
    print(f"   - Time steps: {data.shape[0]}")
    print(f"   - Features: {data.shape[1]}")
    print(f"   - Data type: {data.dtype}")
    
    print(f"\n📊 Sample raw data (first 5 time steps):")
    print("   Time | Feature_0 | Feature_1 | Feature_2 | Feature_3 | Feature_4 | Label")
    print("   -----|-----------|-----------|-----------|-----------|-----------|------")
    for t in range(min(5, len(data))):
        features_str = " | ".join([f"{data[t, i]:8.3f}" for i in range(data.shape[1])])
        print(f"   {t:4d} | {features_str} | {labels[t]:5.0f}")
    
    print(f"\n🏷️  Labels summary:")
    print(f"   - Normal samples: {np.sum(labels == 0)}")
    print(f"   - Anomaly samples: {np.sum(labels == 1)}")
    print(f"   - Anomaly ratio: {np.mean(labels):.1%}")


def visualize_processed_windows(processed_data: Dict):
    """可视化处理后的窗口数据"""
    print("\n" + "="*60)
    print("🪟 PROCESSED WINDOW DATA FORMAT")
    print("="*60)
    
    train_windows = processed_data['train']
    
    print(f"📦 Dataset splits:")
    print(f"   - Train windows: {len(processed_data['train'])}")
    print(f"   - Val windows: {len(processed_data['val'])}")
    print(f"   - Test windows: {len(processed_data['test'])}")
    
    if len(train_windows) == 0:
        print("❌ No windows to visualize!")
        return
    
    # 分析第一个窗口
    sample_window = train_windows[0]
    
    print(f"\n🔍 Sample window structure:")
    print(f"   Window keys: {list(sample_window.keys())}")
    
    # 节点特征
    node_features = sample_window['node_features']
    print(f"\n📊 Node features (node_features):")
    print(f"   - Shape: {node_features.shape}")
    print(f"   - Meaning: [Time_steps, Num_features]")
    print(f"   - Data type: {node_features.dtype}")
    print(f"   - Value range: [{node_features.min():.3f}, {node_features.max():.3f}]")
    
    print(f"\n   Sample node_features (first 3 time steps):")
    print("   Time | Feature_0 | Feature_1 | Feature_2 | Feature_3 | Feature_4")
    print("   -----|-----------|-----------|-----------|-----------|----------")
    for t in range(min(3, node_features.shape[0])):
        features_str = " | ".join([f"{node_features[t, i]:8.3f}" for i in range(node_features.shape[1])])
        print(f"   {t:4d} | {features_str}")
    
    # 时间戳
    timestamps = sample_window['timestamps']
    print(f"\n⏰ Timestamps:")
    print(f"   - Shape: {timestamps.shape}")
    print(f"   - Values: {timestamps[:5].tolist()} ... {timestamps[-2:].tolist()}")
    print(f"   - Meaning: Normalized time from 0 to 1 within the window")
    
    # 边信息
    edge_index = sample_window['edge_index']
    edge_weights = sample_window['edge_weights']
    edge_types = sample_window['edge_types']
    
    print(f"\n🔗 Graph structure:")
    print(f"   - Edge index shape: {edge_index.shape}")
    print(f"   - Edge weights shape: {edge_weights.shape}")
    print(f"   - Edge types shape: {edge_types.shape}")
    print(f"   - Total edges: {edge_index.shape[1]}")
    
    if edge_index.shape[1] > 0:
        print(f"   - Edge weight range: [{edge_weights.min():.3f}, {edge_weights.max():.3f}]")
        print(f"   - Edge types: {torch.unique(edge_types).tolist()}")
        print(f"     * 0 = Self-temporal edges (same node across time)")
        print(f"     * 1 = Neighbor-temporal edges (connected nodes across time)")
        
        # 显示前几条边
        print(f"\n   Sample edges (first 5):")
        print("   Source | Target | Weight | Type | Meaning")
        print("   -------|--------|--------|------|--------")
        for i in range(min(5, edge_index.shape[1])):
            src = edge_index[0, i].item()
            tgt = edge_index[1, i].item()
            weight = edge_weights[i].item()
            edge_type = edge_types[i].item()
            
            # 解析边的含义
            num_features = node_features.shape[1]
            src_time = src // num_features
            src_feature = src % num_features
            tgt_time = tgt // num_features
            tgt_feature = tgt % num_features
            
            if edge_type == 0:
                meaning = f"Feature_{src_feature} t{src_time}→t{tgt_time}"
            else:
                meaning = f"Feature_{src_feature}→Feature_{tgt_feature} t{src_time}→t{tgt_time}"
            
            print(f"   {src:6d} | {tgt:6d} | {weight:6.3f} | {int(edge_type):4d} | {meaning}")
    
    # 标签
    if 'labels' in sample_window:
        labels = sample_window['labels']
        print(f"\n🏷️  Labels:")
        print(f"   - Shape: {labels.shape}")
        print(f"   - Values: {labels.tolist()}")
        print(f"   - Meaning: Anomaly label for each time step in the window")
    
    # 重构目标
    if 'reconstruction_target' in sample_window:
        recon_target = sample_window['reconstruction_target']
        print(f"\n🎯 Reconstruction target:")
        print(f"   - Shape: {recon_target.shape}")
        print(f"   - Meaning: Target for reconstruction loss (same as node_features)")
    
    # 预测目标
    if 'prediction_target' in sample_window:
        pred_target = sample_window['prediction_target']
        print(f"\n🎯 Prediction target:")
        print(f"   - Value: {pred_target.item()}")
        print(f"   - Meaning: Window-level anomaly label (1 if any time step is anomaly)")


def visualize_model_input(sample_window: Dict):
    """可视化模型输入格式"""
    print("\n" + "="*60)
    print("🤖 MODEL INPUT FORMAT (after prepare_batch)")
    print("="*60)
    
    # 模拟prepare_batch的处理
    node_features = sample_window['node_features']
    T, F = node_features.shape
    
    # 添加batch维度
    batched_node_features = node_features.unsqueeze(0)  # [1, T, F]
    
    print(f"📊 Batched node features:")
    print(f"   - Original shape: {node_features.shape} [Time, Features]")
    print(f"   - Batched shape: {batched_node_features.shape} [Batch, Time, Features]")
    print(f"   - Batch size: {batched_node_features.shape[0]} (always 1 for graph data)")
    print(f"   - Time steps: {batched_node_features.shape[1]}")
    print(f"   - Features: {batched_node_features.shape[2]}")
    
    print(f"\n🔗 Graph connectivity:")
    edge_index = sample_window['edge_index']
    if edge_index.shape[1] > 0:
        print(f"   - Edge index shape: {edge_index.shape} [2, Num_edges]")
        print(f"   - Node indexing: 0 to {T * F - 1}")
        print(f"   - Node mapping: node_id = time_step * num_features + feature_id")
        
        # 解释节点编号
        print(f"\n   Node ID mapping example:")
        print("   Node_ID | Time | Feature | Meaning")
        print("   --------|------|---------|--------")
        for t in range(min(3, T)):
            for f in range(min(3, F)):
                node_id = t * F + f
                print(f"   {node_id:7d} | {t:4d} | {f:7d} | Feature_{f} at time {t}")
            if F > 3:
                print("   ...     | ...  | ...     | ...")
                break
    
    print(f"\n🎯 Model expects:")
    print(f"   ✅ node_features: [Batch=1, Time={T}, Features={F}]")
    print(f"   ✅ edge_index: [2, Num_edges] - source and target node IDs")
    print(f"   ✅ edge_weights: [Num_edges] - edge weights")
    print(f"   ✅ edge_types: [Num_edges] - edge type indicators")
    print(f"   ✅ timestamps: [Time] - normalized time points")


def analyze_temporal_graph_structure(sample_window: Dict):
    """分析时序图结构"""
    print("\n" + "="*60)
    print("🕸️  TEMPORAL GRAPH STRUCTURE ANALYSIS")
    print("="*60)
    
    node_features = sample_window['node_features']
    edge_index = sample_window['edge_index']
    edge_types = sample_window['edge_types']
    
    T, F = node_features.shape
    total_nodes = T * F
    
    print(f"📊 Graph statistics:")
    print(f"   - Total nodes: {total_nodes} ({T} time steps × {F} features)")
    print(f"   - Total edges: {edge_index.shape[1]}")
    
    if edge_index.shape[1] > 0:
        # 分析边类型
        self_temporal_edges = torch.sum(edge_types == 0).item()
        neighbor_temporal_edges = torch.sum(edge_types == 1).item()
        
        print(f"   - Self-temporal edges: {self_temporal_edges}")
        print(f"   - Neighbor-temporal edges: {neighbor_temporal_edges}")
        
        print(f"\n🔍 Graph structure explanation:")
        print(f"   1. Self-temporal edges:")
        print(f"      - Connect same feature across consecutive time steps")
        print(f"      - Pattern: Feature_i(t) → Feature_i(t+1)")
        print(f"      - Purpose: Capture temporal evolution of each feature")
        
        print(f"\n   2. Neighbor-temporal edges:")
        print(f"      - Connect related features across consecutive time steps")
        print(f"      - Pattern: Feature_i(t) → Feature_j(t+1) if i,j are correlated")
        print(f"      - Purpose: Capture cross-feature temporal dependencies")
        
        print(f"\n   3. Node indexing in the graph:")
        print(f"      - Each (time, feature) pair becomes a node")
        print(f"      - Node ID = time_step × num_features + feature_index")
        print(f"      - Example: Feature_2 at time_3 → Node ID = 3×{F}+2 = {3*F+2}")


def main():
    """主函数"""
    print("🔍 DATA FORMAT VISUALIZATION")
    print("="*80)
    
    # 1. 创建示例数据
    raw_data, raw_labels = create_sample_data()
    
    # 2. 可视化原始数据
    visualize_raw_data(raw_data, raw_labels)
    
    # 3. 配置预处理器
    config = {
        'look_window': 10,  # 时间窗口大小
        'stride_window': 5,  # 滑动步长
        'missing_rate': 0.0,
        'correlation_threshold': 0.4,
        'normalization_method': 'standard',
        'decay_param': 0.5,
        'target_static_edges': 15,
        'use_adaptive_threshold': True,
    }
    
    print(f"\n⚙️  Preprocessing config:")
    print(f"   - Window size: {config['look_window']} time steps")
    print(f"   - Stride: {config['stride_window']} time steps")
    print(f"   - Target edges: {config['target_static_edges']}")
    
    # 4. 数据预处理
    processor = THeGraLDataProcessor(config)
    
    # 模拟单数据集处理
    processed_data = processor.process_single_dataset(raw_data, raw_labels)
    
    # 5. 可视化处理后的窗口数据
    visualize_processed_windows(processed_data)
    
    # 6. 可视化模型输入格式
    if len(processed_data['train']) > 0:
        sample_window = processed_data['train'][0]
        visualize_model_input(sample_window)
        analyze_temporal_graph_structure(sample_window)
    
    # 7. 总结
    print("\n" + "="*80)
    print("📋 SUMMARY: What the model receives")
    print("="*80)
    print("🎯 The model receives a TEMPORAL GRAPH for each window:")
    print("   • Nodes: Each (time_step, feature) pair is a node")
    print("   • Edges: Connect nodes across time and features")
    print("   • Input: One time window at a time (not single time points)")
    print("   • Purpose: Capture both temporal and cross-feature dependencies")
    
    print(f"\n📊 Data flow:")
    print(f"   Raw data [{raw_data.shape[0]}, {raw_data.shape[1]}]")
    print(f"   ↓ (sliding window)")
    print(f"   Windows [num_windows, {config['look_window']}, {raw_data.shape[1]}]")
    print(f"   ↓ (graph construction)")
    print(f"   Temporal graphs [nodes={config['look_window']*raw_data.shape[1]}, edges=variable]")
    print(f"   ↓ (batch preparation)")
    print(f"   Model input [batch=1, time={config['look_window']}, features={raw_data.shape[1]}]")


if __name__ == "__main__":
    main()