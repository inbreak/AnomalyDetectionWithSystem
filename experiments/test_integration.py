# test_integration.py - 修复版本
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import logging

# 添加项目路径
sys.path.append('..')

from data.dataset_loader import get_swat_dataloader, SWaTDataset
from models.graph_constructor import GraphConstructor

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def analyze_temporal_graph(temporal_graph):
    """分析时序异构图的统计信息"""
    nodes = temporal_graph['nodes']
    self_edges = temporal_graph['self_temporal_edges']
    neighbor_edges = temporal_graph['neighbor_temporal_edges']

    # 节点统计
    node_types_count = {}
    for node in nodes.values():
        node_type = node.node_type
        node_types_count[node_type] = node_types_count.get(node_type, 0) + 1

    # 边权重统计
    self_edge_weights = [edge.weight for edge in self_edges]
    neighbor_edge_weights = [edge.weight for edge in neighbor_edges]

    stats = {
        'num_nodes': len(nodes),
        'num_self_edges': len(self_edges),
        'num_neighbor_edges': len(neighbor_edges),
        'node_types_distribution': node_types_count,
        'avg_self_edge_weight': np.mean(self_edge_weights) if self_edge_weights else 0,
        'avg_neighbor_edge_weight': np.mean(neighbor_edge_weights) if neighbor_edge_weights else 0,
        'total_edges': len(self_edges) + len(neighbor_edges)
    }

    return stats


def visualize_graph_evolution(temporal_graph, sample_idx=0, save_path=None):
    """可视化图的演化模式"""
    nodes = temporal_graph['nodes']
    timestamps = temporal_graph['timestamps']

    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Temporal Heterogeneous Graph Analysis - Sample {sample_idx}', fontsize=16)

    # 1. 节点数量随时间变化
    ax1 = axes[0, 0]
    nodes_per_time = {}
    for (var_id, t), node in nodes.items():
        if t not in nodes_per_time:
            nodes_per_time[t] = 0
        nodes_per_time[t] += 1

    sorted_times = sorted(nodes_per_time.keys())
    node_counts = [nodes_per_time[t] for t in sorted_times]

    ax1.plot(sorted_times, node_counts, 'b-', linewidth=2)
    ax1.set_xlabel('Time (seconds)')
    ax1.set_ylabel('Number of Active Nodes')
    ax1.set_title('Active Nodes Over Time')
    ax1.grid(True, alpha=0.3)

    # 2. 边权重分布
    ax2 = axes[0, 1]
    self_weights = [edge.weight for edge in temporal_graph['self_temporal_edges']]
    neighbor_weights = [edge.weight for edge in temporal_graph['neighbor_temporal_edges']]

    if self_weights:
        ax2.hist(self_weights, bins=30, alpha=0.5, label='Self-temporal edges', color='blue')
    if neighbor_weights:
        ax2.hist(neighbor_weights, bins=30, alpha=0.5, label='Neighbor-temporal edges', color='red')
    ax2.set_xlabel('Edge Weight')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Edge Weight Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. 节点类型分布
    ax3 = axes[1, 0]
    node_types = {}
    for node in nodes.values():
        node_type = f"Type {node.node_type}"
        node_types[node_type] = node_types.get(node_type, 0) + 1

    if node_types:
        labels = list(node_types.keys())
        sizes = list(node_types.values())
        colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99'][:len(labels)]

        ax3.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax3.set_title('Node Type Distribution')

    # 4. 静态权重矩阵热图
    ax4 = axes[1, 1]
    static_weights = temporal_graph['static_weights'].numpy()

    # 只显示前20x20的子矩阵以便可视化
    max_vars = min(20, static_weights.shape[0])
    im = ax4.imshow(static_weights[:max_vars, :max_vars], cmap='YlOrRd', aspect='auto')
    ax4.set_xlabel('Variable Index')
    ax4.set_ylabel('Variable Index')
    ax4.set_title(f'Static Weight Matrix (First {max_vars}x{max_vars})')
    plt.colorbar(im, ax=ax4)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved visualization to {save_path}")

    plt.show()


def test_single_sample(data_loader, graph_constructor, device='cpu'):
    """测试单个样本的处理流程"""
    try:
        # 获取一个批次
        batch = next(iter(data_loader))

        logger.info("\n=== Testing Single Sample ===")
        logger.info(f"Batch size: {batch['data'].shape[0]}")
        logger.info(f"Window size: {batch['data'].shape[1]}")
        logger.info(f"Number of features: {batch['data'].shape[2]}")

        # 选择第一个样本
        sample_idx = 0
        multivariate_data = batch['multivariate_data'][sample_idx]  # [num_vars, time_steps, 1]
        timestamps = batch['timestamps'][sample_idx]  # [time_steps]

        # 获取node_types - 确保是Python列表
        node_types = batch['node_types']
        if torch.is_tensor(node_types):
            # 如果是tensor，转换为列表
            if len(node_types.shape) > 1:
                # 如果是2D tensor (batched)，取第一个
                node_types_list = node_types[0].cpu().numpy().tolist()
            else:
                # 如果是1D tensor
                node_types_list = node_types.cpu().numpy().tolist()
        else:
            # 如果已经是列表
            node_types_list = node_types

        label = batch['label'][sample_idx].item()

        logger.info(f"\nSample {sample_idx}:")
        logger.info(f"  Label: {'Anomaly' if label == 1 else 'Normal'}")
        logger.info(f"  Number of variables: {multivariate_data.shape[0]}")
        logger.info(f"  Time steps: {multivariate_data.shape[1]}")
        logger.info(f"  Number of node types: {len(node_types_list)}")
        logger.info(f"  Node types unique values: {sorted(set(node_types_list))}")
        logger.info(f"  Node types distribution: Type 0: {node_types_list.count(0)}, Type 1: {node_types_list.count(1)}")

        # 验证数据一致性
        if multivariate_data.shape[0] != len(node_types_list):
            logger.error(
                f"Mismatch: multivariate_data has {multivariate_data.shape[0]} variables, but node_types has {len(node_types_list)} entries")
            raise ValueError("Data dimension mismatch")

        # 构建时序异构图
        logger.info("\nConstructing temporal heterogeneous graph...")

        with torch.no_grad():
            temporal_graph = graph_constructor(
                multivariate_data.to(device),
                timestamps.tolist(),
                node_types_list
            )

        # 分析图统计信息
        stats = analyze_temporal_graph(temporal_graph)

        logger.info("\n=== Graph Statistics ===")
        for key, value in stats.items():
            logger.info(f"  {key}: {value}")

        return temporal_graph, stats, label

    except Exception as e:
        logger.error(f"Error in test_single_sample: {e}")
        import traceback
        traceback.print_exc()
        raise


def test_batch_processing(data_loader, graph_constructor, num_batches=5, device='cpu'):
    """测试批次处理和统计"""
    all_stats = []
    anomaly_count = 0

    logger.info(f"\n=== Testing {num_batches} Batches ===")

    for batch_idx, batch in enumerate(data_loader):
        if batch_idx >= num_batches:
            break

        batch_size = batch['data'].shape[0]
        batch_anomalies = 0

        # 获取node_types（所有样本共享）
        node_types = batch['node_types']
        if torch.is_tensor(node_types):
            if len(node_types.shape) > 1:
                node_types_list = node_types[0].cpu().numpy().tolist()
            else:
                node_types_list = node_types.cpu().numpy().tolist()
        else:
            node_types_list = node_types

        # 处理批次中的每个样本
        for i in range(batch_size):
            multivariate_data = batch['multivariate_data'][i]
            timestamps = batch['timestamps'][i]
            label = batch['label'][i].item()

            if label == 1:
                batch_anomalies += 1
                anomaly_count += 1

            # 构建图
            with torch.no_grad():
                temporal_graph = graph_constructor(
                    multivariate_data.to(device),
                    timestamps.tolist(),
                    node_types_list
                )

            # 收集统计信息
            stats = analyze_temporal_graph(temporal_graph)
            stats['label'] = label
            all_stats.append(stats)

        logger.info(f"  Batch {batch_idx + 1}: {batch_anomalies}/{batch_size} anomalies")

    # 汇总统计
    total_samples = len(all_stats)
    if total_samples > 0:
        avg_nodes = np.mean([s['num_nodes'] for s in all_stats])
        avg_self_edges = np.mean([s['num_self_edges'] for s in all_stats])
        avg_neighbor_edges = np.mean([s['num_neighbor_edges'] for s in all_stats])

        logger.info(f"\n=== Batch Summary ===")
        logger.info(f"  Total samples processed: {total_samples}")
        logger.info(f"  Total anomalies: {anomaly_count} ({anomaly_count / total_samples * 100:.2f}%)")
        logger.info(f"  Average nodes per graph: {avg_nodes:.2f}")
        logger.info(f"  Average self-temporal edges: {avg_self_edges:.2f}")
        logger.info(f"  Average neighbor-temporal edges: {avg_neighbor_edges:.2f}")

    return all_stats


def main():
    """主测试函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # 1. 加载数据
    logger.info("\n=== Loading Data ===")

    # 根据您的数据集位置修改路径
    data_path = '/home/gxx/home/gxx/paper/THeGraL-AD/data/raw/SWaT_Dataset.xlsx'

    # 检查文件是否存在
    if not os.path.exists(data_path):
        logger.error(f"Data file not found at: {data_path}")
        # 尝试其他可能的路径
        alternative_paths = [
            './data/raw/SWaT_Dataset.xlsx',
            '../data/raw/SWaT_Dataset.xlsx',
            './data/raw/swat_dataset.xlsx',
            '../data/raw/swat_dataset.xlsx',
        ]
        for alt_path in alternative_paths:
            if os.path.exists(alt_path):
                data_path = alt_path
                logger.info(f"Found data file at: {data_path}")
                break
        else:
            logger.error("No data file found")
            return

    try:
        train_loader, val_loader, test_loader = get_swat_dataloader(
            data_path=data_path,
            batch_size=32,
            window_size=100,
            stride=50,
            num_workers=0  # 设置为0以便调试
        )
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        import traceback
        traceback.print_exc()
        return

    # 2. 初始化图构建器
    logger.info("\n=== Initializing Graph Constructor ===")

    try:
        # 获取一个样本批次来确定参数
        sample_batch = next(iter(train_loader))

        # 获取node_types并转换为Python列表
        node_types = sample_batch['node_types']
        if torch.is_tensor(node_types):
            if len(node_types.shape) > 1:
                node_types_sample = node_types[0].cpu().numpy().tolist()
            else:
                node_types_sample = node_types.cpu().numpy().tolist()
        else:
            node_types_sample = node_types

        # 计算节点类型数量 - 确保使用Python内置的max函数
        unique_types = sorted(set(node_types_sample))
        num_node_types = int(max(unique_types)) + 1  # 转换为int确保是Python数值

        logger.info(f"Number of node types: {num_node_types}")
        logger.info(f"Unique node types in data: {unique_types}")
        logger.info(f"Node types are: {type(unique_types[0]) if unique_types else 'No types found'}")

        num_features = 1  # 每个变量作为一个节点，特征维度为1

        graph_constructor = GraphConstructor(
            num_features=num_features,
            num_node_types=num_node_types,
            correlation_threshold=0.3,
            decay_lambda=0.1,
            temperature=1.0,
            static_weight_ratio=0.5
        ).to(device)

        # 3. 测试单个样本
        temporal_graph, stats, label = test_single_sample(
            train_loader, graph_constructor, device
        )

        # 4. 可视化
        logger.info("\n=== Visualizing Graph Structure ===")

        # 创建输出目录
        os.makedirs('./outputs/figures', exist_ok=True)

        visualize_graph_evolution(
            temporal_graph,
            sample_idx=0,
            save_path='./outputs/figures/temporal_graph_analysis.png'
        )

        # 5. 批次处理测试
        batch_stats = test_batch_processing(
            train_loader, graph_constructor, num_batches=3, device=device
        )

        logger.info("\n=== Test Completed Successfully ===")

    except Exception as e:
        logger.error(f"Error during processing: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()