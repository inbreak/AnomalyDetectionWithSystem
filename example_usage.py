# correct_config.py
from data.data_loader import THeGraLDataLoader
from data.preprocessor import THeGraLDataProcessor

# 精确控制边数的配置
config = {
    'look_window': 20,
    'stride_window': 1,
    'missing_rate': 0.1,
    'correlation_threshold': 0.3,  # 这个在新方法中主要用于基础过滤
    'normalization_method': 'standard',
    'decay_param': 1.0,
    'data_dir': './data/datasets',

    # 关键：直接指定边数
    'target_static_edges': 250,  # 直接指定目标边数
    'max_static_edges': 280,  # 最大边数
    'min_static_edges': 220,  # 最小边数

    # 图构建策略
    'use_multilevel_graph': True,  # 启用多层次图（但受边数限制）
    'use_causal_edges': True,  # 启用因果边（但受边数限制）
    'use_adaptive_threshold': True,  # 启用自适应阈值
}

print("=== 精确边数控制配置 ===")
print(f"目标静态边数: {config['target_static_edges']}")
print(f"预期时间边数: {1140 + 19 * config['target_static_edges']} = {1140 + 19 * 250}")

# 运行测试
loader = THeGraLDataLoader(config)
processor = THeGraLDataProcessor(config)

print("\n=== 数据加载阶段 ===")
raw_data = loader.load_dataset('ICAD', file_path='./data/datasets/icad/dataSet.csv')
print(f"✓ 数据加载完成: {raw_data['data'].shape}")

print("\n=== 数据预处理阶段 ===")
processed_data = processor.process_complete_pipeline(raw_data)

# 验证结果
static_edges = processed_data['static_graph']['edge_index'].shape[1]
sample_window = processed_data['train'][0]
temporal_edges = sample_window['edge_index'].shape[1]

print(f"\n=== 结果验证 ===")
print(f"静态边数: {static_edges} (目标: {config['target_static_edges']})")
print(f"时间边数: {temporal_edges}")
print(f"预期时间边数: {1140 + 19 * static_edges}")
print(f"边数控制成功: {'✓' if config['min_static_edges'] <= static_edges <= config['max_static_edges'] else '✗'}")

# 详细分析
graph_quality = processed_data['graph_quality']
print(f"\n图质量分析:")
print(f"  连通分量数: {graph_quality['num_components']}")
print(f"  最大连通分量: {graph_quality['largest_component_size']}/60")
print(f"  连通性: {graph_quality['connectivity_percent']:.1f}%")