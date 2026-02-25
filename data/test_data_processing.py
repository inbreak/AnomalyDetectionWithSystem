"""
数据预处理模块测试案例
"""

import numpy as np
import pandas as pd
import torch
import os
import tempfile
import unittest
from unittest.mock import patch
import sys

sys.path.append('..')

from data.data_loader import THeGraLDataLoader
from data.preprocessor import THeGraLDataProcessor


class TestDataProcessing(unittest.TestCase):

    def setUp(self):
        """测试前准备"""
        self.config = {
            'look_window': 10,
            'stride_window': 1,
            'missing_rate': 0.1,
            'correlation_threshold': 0.3,
            'normalization_method': 'standard',
            'decay_param': 1.0,
            'data_dir': './test_data'
        }

        # 创建临时测试数据
        self.temp_dir = tempfile.mkdtemp()
        self.create_test_data()

    def create_test_data(self):
        """创建测试数据"""
        # 创建ICAD格式的测试数据
        np.random.seed(42)
        time_steps = 100
        num_features = 5

        # 生成模拟数据
        data = np.random.randn(time_steps, num_features).astype(np.float32)
        # 添加一些相关性
        data[:, 1] = data[:, 0] * 0.8 + np.random.randn(time_steps) * 0.2
        data[:, 2] = data[:, 0] * 0.5 + data[:, 1] * 0.3 + np.random.randn(time_steps) * 0.2

        # 创建标签（10%异常）
        labels = np.zeros(time_steps)
        anomaly_indices = np.random.choice(time_steps, size=int(time_steps * 0.1), replace=False)
        labels[anomaly_indices] = 1

        # 创建DataFrame
        df = pd.DataFrame(data, columns=[f'feature_{i}' for i in range(num_features)])
        df['Date'] = pd.date_range('2020-01-01', periods=time_steps, freq='D')
        df['anomaly_label'] = labels

        # 保存为CSV
        os.makedirs(os.path.join(self.temp_dir, 'icad'), exist_ok=True)
        csv_path = os.path.join(self.temp_dir, 'icad', 'test_data.csv')
        df.to_csv(csv_path, index=False)

        self.test_csv_path = csv_path
        self.test_data = data
        self.test_labels = labels

    def test_data_loader_icad(self):
        """测试ICAD数据加载"""
        loader = THeGraLDataLoader(self.config)
        data, labels = loader.load_icad_data(self.test_csv_path)

        self.assertEqual(data.shape[0], 100)
        self.assertEqual(data.shape[1], 5)
        self.assertEqual(len(labels), 100)
        self.assertEqual(data.dtype, np.float32)
        self.assertEqual(labels.dtype, np.float32)

    def test_data_loader_dataset_interface(self):
        """测试统一数据加载接口"""
        loader = THeGraLDataLoader(self.config)
        raw_data = loader.load_dataset('ICAD', file_path=self.test_csv_path)

        self.assertEqual(raw_data['dataset_type'], 'single')
        self.assertIsNotNone(raw_data['data'])
        self.assertIsNotNone(raw_data['labels'])
        self.assertIsNone(raw_data['train_data'])

    def test_preprocessor_initialization(self):
        """测试预处理器初始化"""
        processor = THeGraLDataProcessor(self.config)

        self.assertEqual(processor.look_window, 10)
        self.assertEqual(processor.stride_window, 1)
        self.assertEqual(processor.missing_rate, 0.1)
        self.assertEqual(processor.correlation_threshold, 0.3)

    def test_normalization(self):
        """测试数据标准化"""
        processor = THeGraLDataProcessor(self.config)

        train_data = np.random.randn(50, 5).astype(np.float32)
        test_data = np.random.randn(30, 5).astype(np.float32)

        norm_train, norm_test = processor.normalize_data(train_data, test_data)

        # 检查标准化后的统计特性
        self.assertAlmostEqual(np.mean(norm_train), 0, places=1)
        self.assertAlmostEqual(np.std(norm_train), 1, places=1)
        self.assertEqual(norm_train.shape, train_data.shape)
        self.assertEqual(norm_test.shape, test_data.shape)

    def test_static_graph_construction(self):
        """测试静态图构建"""
        processor = THeGraLDataProcessor(self.config)

        # 创建有相关性的数据
        data = np.random.randn(100, 4).astype(np.float32)
        data[:, 1] = data[:, 0] * 0.9 + np.random.randn(100) * 0.1  # 强相关

        edge_index, edge_weights = processor.build_static_graph(data)

        self.assertEqual(edge_index.shape[0], 2)  # [2, num_edges]
        self.assertEqual(len(edge_weights), edge_index.shape[1])
        self.assertTrue(torch.all(edge_weights >= 0))
        self.assertTrue(torch.all(edge_weights <= 1))

    def test_temporal_windows_creation(self):
        """测试时间窗口创建"""
        processor = THeGraLDataProcessor(self.config)

        data = np.random.randn(50, 3).astype(np.float32)
        labels = np.random.randint(0, 2, 50).astype(np.float32)

        windows = processor.create_temporal_windows(data, labels)

        expected_windows = (50 - 10) // 1 + 1  # 41个窗口
        self.assertEqual(len(windows), expected_windows)

        # 检查第一个窗口
        first_window = windows[0]
        self.assertEqual(first_window['node_features'].shape, (10, 3))
        self.assertEqual(len(first_window['labels']), 10)
        self.assertEqual(len(first_window['timestamps']), 10)

    def test_temporal_edges(self):
        """测试时间边添加"""
        processor = THeGraLDataProcessor(self.config)

        window_data = torch.randn(5, 3)  # [time_steps, num_nodes]
        static_edge_index = torch.tensor([[0, 1], [1, 2]]).T  # [2, num_edges]
        static_edge_weights = torch.tensor([0.8, 0.6])
        timestamps = torch.linspace(0, 1, 5)

        edge_index, edge_weights, edge_types = processor.add_temporal_edges(
            window_data, static_edge_index, static_edge_weights, timestamps
        )

        # 应该有自时间边和邻居时间边
        self.assertTrue(edge_index.shape[1] > 0)
        self.assertEqual(len(edge_weights), edge_index.shape[1])
        self.assertEqual(len(edge_types), edge_index.shape[1])

        # 检查边类型
        self.assertTrue(torch.any(edge_types == 0))  # 自时间边
        self.assertTrue(torch.any(edge_types == 1))  # 邻居时间边

    def test_missing_values_simulation(self):
        """测试缺失值模拟"""
        processor = THeGraLDataProcessor(self.config)

        # 创建无缺失值的窗口
        windows = [{
            'node_features': torch.randn(10, 3),
            'labels': torch.zeros(10),
            'timestamps': torch.linspace(0, 1, 10)
        }]

        # 模拟缺失值
        windows_with_missing = processor.simulate_missing_values(windows)

        # 检查是否有NaN值
        node_features = windows_with_missing[0]['node_features']
        nan_count = torch.isnan(node_features).sum().item()
        expected_missing = int(10 * 3 * 0.1)  # 大约3个缺失值

        self.assertGreater(nan_count, 0)
        self.assertLessEqual(nan_count, expected_missing + 2)  # 允许一些随机性

    def test_complete_pipeline_single_dataset(self):
        """测试完整的单数据集处理流程"""
        loader = THeGraLDataLoader(self.config)
        processor = THeGraLDataProcessor(self.config)

        # 加载数据
        raw_data = loader.load_dataset('ICAD', file_path=self.test_csv_path)

        # 处理数据
        processed_data = processor.process_complete_pipeline(raw_data)

        # 检查结果
        self.assertIn('train', processed_data)
        self.assertIn('val', processed_data)
        self.assertIn('test', processed_data)
        self.assertIn('static_graph', processed_data)
        self.assertIn('num_features', processed_data)
        self.assertIn('statistics', processed_data)

        # 检查数据一致性
        total_windows = (len(processed_data['train']) +
                         len(processed_data['val']) +
                         len(processed_data['test']))

        self.assertGreater(total_windows, 0)
        self.assertEqual(processed_data['num_features'], 5)

    def test_data_loaders_creation(self):
        """测试PyTorch数据加载器创建"""
        loader = THeGraLDataLoader(self.config)
        processor = THeGraLDataProcessor(self.config)

        # 处理数据
        raw_data = loader.load_dataset('ICAD', file_path=self.test_csv_path)
        processed_data = processor.process_complete_pipeline(raw_data)

        # 创建数据加载器
        train_loader, val_loader, test_loader = loader.create_data_loaders(
            processed_data['train'],
            processed_data['val'],
            processed_data['test'],
            batch_size=4
        )

        # 检查数据加载器
        self.assertIsNotNone(train_loader)
        self.assertIsNotNone(val_loader)
        self.assertIsNotNone(test_loader)

        # 测试数据加载
        for batch in train_loader:
            if isinstance(batch, list):
                sample = batch[0]
            else:
                sample = batch

            self.assertIn('node_features', sample)
            self.assertIn('edge_index', sample)
            self.assertIn('edge_weights', sample)
            break  # 只测试第一个batch

    def test_error_handling(self):
        """测试错误处理"""
        # 测试无效配置
        with self.assertRaises(ValueError):
            THeGraLDataProcessor({'look_window': -1})

        with self.assertRaises(ValueError):
            THeGraLDataProcessor({'look_window': 10, 'missing_rate': 1.5})

        # 测试文件不存在
        loader = THeGraLDataLoader(self.config)
        with self.assertRaises(FileNotFoundError):
            loader.load_icad_data('nonexistent_file.csv')

    def tearDown(self):
        """清理测试文件"""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)


def run_integration_test():
    """集成测试"""
    print("Running integration test...")

    # 创建测试配置
    config = {
        'look_window': 20,
        'stride_window': 5,
        'missing_rate': 0.0,
        'correlation_threshold': 0.5,
        'normalization_method': 'standard',
        'decay_param': 1.0,
        'data_dir': './test_data'
    }

    # 创建模拟ICAD数据
    np.random.seed(42)
    time_steps = 200
    num_features = 10

    data = np.random.randn(time_steps, num_features).astype(np.float32)
    # 添加相关性
    for i in range(1, num_features):
        data[:, i] = data[:, i - 1] * 0.3 + data[:, i] * 0.7

    labels = np.random.randint(0, 2, time_steps).astype(np.float32)

    # 创建临时CSV文件
    df = pd.DataFrame(data, columns=[f'feature_{i}' for i in range(num_features)])
    df['Date'] = pd.date_range('2020-01-01', periods=time_steps, freq='D')
    df['anomaly_label'] = labels

    os.makedirs('./test_data/icad', exist_ok=True)
    csv_path = './test_data/icad/integration_test.csv'
    df.to_csv(csv_path, index=False)

    try:
        # 完整流程测试
        loader = THeGraLDataLoader(config)
        processor = THeGraLDataProcessor(config)

        print("Loading data...")
        raw_data = loader.load_dataset('ICAD', file_path=csv_path)

        print("Processing data...")
        processed_data = processor.process_complete_pipeline(raw_data)

        print("Creating data loaders...")
        train_loader, val_loader, test_loader = loader.create_data_loaders(
            processed_data['train'],
            processed_data['val'],
            processed_data['test'],
            batch_size=8
        )

        # 输出统计信息
        stats = processed_data['statistics']
        print(f"Statistics:")
        print(f"  Total windows: {stats['total_windows']}")
        print(f"  Train windows: {stats['train_windows']}")
        print(f"  Val windows: {stats['val_windows']}")
        print(f"  Test windows: {stats['test_windows']}")
        print(f"  Number of features: {stats['num_features']}")
        print(f"  Data length: {stats['data_length']}")

        # 测试数据加载
        print("Testing data loading...")
        for i, batch in enumerate(train_loader):
            if isinstance(batch, list):
                sample = batch[0]
            else:
                sample = batch

            print(f"  Batch {i + 1}:")
            print(f"    Node features shape: {sample['node_features'].shape}")
            print(f"    Edge index shape: {sample['edge_index'].shape}")
            print(f"    Edge weights shape: {sample['edge_weights'].shape}")
            print(f"    Labels shape: {sample['labels'].shape}")

            if i >= 2:  # 只测试前3个batch
                break

        print("Integration test completed successfully!")

    finally:
        # 清理测试文件
        import shutil
        shutil.rmtree('./test_data', ignore_errors=True)


if __name__ == '__main__':
    # 运行单元测试
    print("Running unit tests...")
    unittest.main(argv=[''], exit=False, verbosity=2)

    print("\n" + "=" * 50)

    # 运行集成测试
    run_integration_test()