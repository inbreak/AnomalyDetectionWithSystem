# example_usage.py
"""
使用示例
"""

from data.data_loader import THeGraLDataLoader
from data.preprocessor import THeGraLDataProcessor

# 配置参数
config = {
    'look_window': 20,
    'stride_window': 1,
    'missing_rate': 0.1,
    'correlation_threshold': 0.5,
    'normalization_method': 'standard',
    'decay_param': 1.0,
    'data_dir': './data/datasets'
}

# 初始化
loader = THeGraLDataLoader(config)
processor = THeGraLDataProcessor(config)

# 加载数据
raw_data = loader.load_dataset('ICAD', file_path='./data/datasets/icad/dataSet.csv')

# 处理数据
processed_data = processor.process_complete_pipeline(raw_data)

# 创建数据加载器
train_loader, val_loader, test_loader = loader.create_data_loaders(
    processed_data['train'],
    processed_data['val'],
    processed_data['test'],
    batch_size=32
)

print("Data processing completed!")
print(f"Train batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")
print(f"Test batches: {len(test_loader)}")