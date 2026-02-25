"""
数据预处理管道测试脚本
"""

import numpy as np
import pandas as pd
import os
import sys
from typing import Dict

# 添加项目路径
sys.path.append('.')

from data.unified_data_loader import UnifiedDataLoader
from data.preprocessor import THeGraLDataProcessor
from enhanced_anomaly_injector import prepare_enhanced_labeled_dataset
from utils.config_validator import validate_and_recommend


def create_test_data():
    """创建测试数据"""
    print("📊 Creating test data...")
    
    # 创建模拟ICAD数据
    np.random.seed(42)
    n_samples = 1000
    n_features = 20
    
    # 生成基础数据
    data = np.random.randn(n_samples, n_features).astype(np.float32)
    
    # 添加一些相关性
    for i in range(1, min(5, n_features)):
        data[:, i] = data[:, 0] * 0.6 + data[:, i] * 0.4
    
    # 添加时间趋势
    time_trend = np.linspace(0, 1, n_samples)
    for i in range(min(3, n_features)):
        data[:, i] += time_trend * 0.5
    
    # 创建DataFrame
    feature_names = [f'feature_{i}' for i in range(n_features)]
    df = pd.DataFrame(data, columns=feature_names)
    df['Date'] = pd.date_range('2020-01-01', periods=n_samples, freq='D')
    
    # 保存测试数据
    os.makedirs('./data/datasets/icad', exist_ok=True)
    test_file = './data/datasets/icad/test_dataset.csv'
    df.to_csv(test_file, index=False)
    
    print(f"✅ Test data created: {test_file}")
    print(f"   Shape: {df.shape}")
    print(f"   Features: {n_features}")
    print(f"   Samples: {n_samples}")
    
    return test_file


def test_unified_data_loader():
    """测试统一数据加载器"""
    print("\n" + "="*60)
    print("🔄 Testing Unified Data Loader")
    print("="*60)
    
    config = {
        'data_dir': './data/datasets'
    }
    
    loader = UnifiedDataLoader(config)
    
    try:
        # 测试ICAD数据加载
        raw_data = loader.load_dataset('ICAD')
        
        print("✅ ICAD data loading successful:")
        print(f"   Dataset type: {raw_data['dataset_type']}")
        print(f"   Train data shape: {raw_data['train_data'].shape}")
        print(f"   Test data shape: {raw_data['test_data'].shape}")
        print(f"   Train labels: {np.sum(raw_data['train_labels'])}/{len(raw_data['train_labels'])}")
        print(f"   Test labels: {np.sum(raw_data['test_labels'])}/{len(raw_data['test_labels'])}")
        
        return raw_data
        
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return None


def test_enhanced_anomaly_injection():
    """测试增强版异常注入"""
    print("\n" + "="*60)
    print("🔄 Testing Enhanced Anomaly Injection")
    print("="*60)
    
    config = {
        'train_ratio': 0.6,
        'val_ratio': 0.2,
        'anomaly_ratio': 0.08,
        'contamination_ratio': 0.02,
        'temporal_spread': 3,
        'random_seed': 42
    }
    
    try:
        test_file = './data/datasets/icad/test_dataset.csv'
        enhanced_data = prepare_enhanced_labeled_dataset(test_file, config)
        
        print("✅ Enhanced anomaly injection successful:")
        print(f"   Train: {enhanced_data['train_data'].shape}, anomalies: {np.sum(enhanced_data['train_labels'])}")
        print(f"   Val: {enhanced_data['val_data'].shape}, anomalies: {np.sum(enhanced_data['val_labels'])}")
        print(f"   Test: {enhanced_data['test_data'].shape}, anomalies: {np.sum(enhanced_data['test_labels'])}")
        
        return enhanced_data
        
    except Exception as e:
        print(f"❌ Enhanced anomaly injection failed: {e}")
        return None


def test_preprocessing_pipeline():
    """测试完整预处理管道"""
    print("\n" + "="*60)
    print("🔄 Testing Preprocessing Pipeline")
    print("="*60)
    
    # 配置参数
    config = {
        'look_window': 15,
        'stride_window': 3,
        'missing_rate': 0.0,
        'correlation_threshold': 0.4,
        'normalization_method': 'standard',
        'decay_param': 0.5,
        'target_static_edges': 50,
        'use_multilevel_graph': True,
        'use_adaptive_threshold': True,
    }
    
    try:
        # 1. 数据加载
        loader = UnifiedDataLoader(config)
        raw_data = loader.load_dataset('ICAD')
        
        # 2. 配置验证
        data_info = {
            'num_features': raw_data['train_data'].shape[1],
            'data_length': raw_data['train_data'].shape[0]
        }
        
        validation_result = validate_and_recommend(config, 'ICAD', data_info)
        
        if not validation_result['validation']['valid']:
            print("⚠️  Using recommended config due to validation errors")
            config.update(validation_result['recommended_config'])
        
        # 3. 数据预处理
        processor = THeGraLDataProcessor(config)
        processed_data = processor.process_complete_pipeline(raw_data)
        
        print("✅ Preprocessing pipeline successful:")
        print(f"   Train windows: {len(processed_data['train'])}")
        print(f"   Val windows: {len(processed_data['val'])}")
        print(f"   Test windows: {len(processed_data['test'])}")
        print(f"   Features: {processed_data['num_features']}")
        
        # 图质量报告
        graph_quality = processed_data['graph_quality']
        print(f"\n📊 Graph Quality:")
        print(f"   Static edges: {graph_quality['static_edges']}")
        print(f"   Components: {graph_quality['num_components']}")
        print(f"   Connectivity: {graph_quality['connectivity_percent']:.1f}%")
        print(f"   Quality score: {graph_quality['quality_score']}/100")
        
        # 检查第一个窗口
        if len(processed_data['train']) > 0:
            sample_window = processed_data['train'][0]
            print(f"\n🔍 Sample Window Analysis:")
            print(f"   Node features: {sample_window['node_features'].shape}")
            print(f"   Edge index: {sample_window['edge_index'].shape}")
            print(f"   Edge weights: {sample_window['edge_weights'].shape}")
            print(f"   Timestamps: {len(sample_window['timestamps'])}")
            print(f"   Has labels: {'labels' in sample_window}")
            print(f"   Has reconstruction target: {'reconstruction_target' in sample_window}")
        
        return processed_data
        
    except Exception as e:
        print(f"❌ Preprocessing pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_data_consistency():
    """测试数据一致性"""
    print("\n" + "="*60)
    print("🔄 Testing Data Consistency")
    print("="*60)
    
    try:
        # 测试多次运行的一致性
        config = {
            'look_window': 10,
            'stride_window': 2,
            'missing_rate': 0.0,
            'correlation_threshold': 0.5,
            'normalization_method': 'standard',
            'target_static_edges': 30,
            'random_seed': 42  # 固定随机种子
        }
        
        results = []
        for run in range(3):
            print(f"   Run {run + 1}/3...")
            
            loader = UnifiedDataLoader(config)
            raw_data = loader.load_dataset('ICAD')
            
            processor = THeGraLDataProcessor(config)
            processed_data = processor.process_complete_pipeline(raw_data)
            
            results.append({
                'train_windows': len(processed_data['train']),
                'static_edges': processed_data['graph_quality']['static_edges'],
                'first_window_shape': processed_data['train'][0]['node_features'].shape if processed_data['train'] else None
            })
        
        # 检查一致性
        consistent = all(
            r['train_windows'] == results[0]['train_windows'] and
            r['static_edges'] == results[0]['static_edges'] and
            r['first_window_shape'] == results[0]['first_window_shape']
            for r in results
        )
        
        if consistent:
            print("✅ Data consistency test passed")
            print(f"   All runs produced: {results[0]['train_windows']} windows, {results[0]['static_edges']} edges")
        else:
            print("❌ Data consistency test failed")
            for i, r in enumerate(results):
                print(f"   Run {i+1}: {r}")
        
        return consistent
        
    except Exception as e:
        print(f"❌ Consistency test failed: {e}")
        return False


def main():
    """主测试函数"""
    print("🧪 Data Preprocessing Pipeline Test Suite")
    print("="*80)
    
    # 创建测试数据
    test_file = create_test_data()
    
    # 测试各个组件
    tests = [
        ("Unified Data Loader", test_unified_data_loader),
        ("Enhanced Anomaly Injection", test_enhanced_anomaly_injection),
        ("Preprocessing Pipeline", test_preprocessing_pipeline),
        ("Data Consistency", test_data_consistency),
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            result = test_func()
            results[test_name] = result is not None and result is not False
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results[test_name] = False
    
    # 总结
    print("\n" + "="*80)
    print("📋 Test Results Summary")
    print("="*80)
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, passed_test in results.items():
        status = "✅ PASSED" if passed_test else "❌ FAILED"
        print(f"   {test_name}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Your preprocessing pipeline is ready.")
    else:
        print("⚠️  Some tests failed. Please check the issues above.")
    
    # 清理测试文件
    try:
        os.remove(test_file)
        print(f"\n🧹 Cleaned up test file: {test_file}")
    except:
        pass


if __name__ == "__main__":
    main()