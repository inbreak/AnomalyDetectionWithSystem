"""
WADI数据集训练脚本
使用THeGraL-AD模型进行水处理系统异常检测
"""

import torch
import os
from trainer import AnomalyDetectionTrainer


def get_wadi_config():
    """WADI数据集配置"""
    config = {
        # ===================== 数据配置 =====================
        'data_dir': './data/datasets',
        'look_window': 12,  # 时间窗口大小（12分钟）
        'stride_window': 6,  # 滑动步长
        'missing_rate': 0.0,
        
        # ===================== 训练集划分 =====================
        'train_ratio': 0.6,  # 60%训练
        'val_ratio': 0.2,    # 20%验证
        # 剩余20%测试
        
        # ===================== 图构建配置 =====================
        'correlation_threshold': 0.4,
        'target_connectivity': 0.08,
        'use_multilevel_graph': True,
        'use_causal_edges': False,
        'use_adaptive_threshold': True,
        'target_static_edges': 300,  # WADI特征较多，增加边数
        'max_static_edges': 400,
        'min_static_edges': 250,
        'decay_param': 0.5,
        
        # ===================== 模型架构配置 =====================
        'num_features': 127,  # WADI有127个特征
        'hidden_dim': 128,    # 隐藏层维度（必须能被num_attention_heads整除）
        'time_encoding_dim': 32,
        'num_edge_types': 2,
        'num_attention_heads': 8,
        'ode_hidden_dim': 64,
        'decoder_layers': 2,
        'dropout': 0.15,
        
        # ===================== 编码器配置 =====================
        'use_homogeneous_encoder': True,  # 使用同构编码器
        
        # ===================== NCDE配置 =====================
        'use_ode_solver': False,  # 建议先用False测试，稳定后可改为True
        'ode_method': 'euler',
        'ode_rtol': 1e-3,
        'ode_atol': 1e-4,
        
        # ===================== 损失函数配置 =====================
        'lambda1': 1.5,  # 重构损失权重
        'lambda2': 1.0,  # 预测损失权重
        'lambda3': 0.02,  # L2正则化权重
        'alpha': 0.7,    # 重构误差权重
        'beta': 0.3,     # 预测误差权重
        
        # ===================== 训练配置 =====================
        'epochs': 100,
        'batch_size': 1,  # 图数据建议batch_size=1
        'learning_rate': 0.001,
        'weight_decay': 1e-5,
        'patience': 20,  # 早停耐心值
        'gradient_clip': 1.0,
        
        # ===================== 系统配置 =====================
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'use_checkpoint': True,  # 梯度检查点（节省内存）
        'checkpoint_threshold': 1e6,
        'save_dir': './checkpoints/wadi',
        'debug': False,
        'num_workers': 0,
        'pin_memory': True,
        'random_seed': 42,
    }
    
    return config


def get_wadi_quick_test_config():
    """WADI快速测试配置（用于验证代码是否正常运行）"""
    config = get_wadi_config()
    
    # 快速测试修改
    config['epochs'] = 10  # 减少训练轮数
    config['look_window'] = 8  # 减小窗口
    config['target_static_edges'] = 200  # 减少边数
    config['hidden_dim'] = 96  # 减小模型
    config['patience'] = 5
    
    return config


def main(quick_test=False):
    """WADI数据集训练主函数"""
    
    # 获取配置
    if quick_test:
        print("🚀 Running in QUICK TEST mode (reduced epochs and model size)")
        config = get_wadi_quick_test_config()
    else:
        config = get_wadi_config()
    
    # 创建训练器
    # 如果有多个GPU，可以指定gpu_id，例如：gpu_id=0 或 gpu_id=1
    # 如果只有一个GPU或使用CPU，gpu_id=None即可
    gpu_id = 0 if torch.cuda.is_available() else None
    trainer = AnomalyDetectionTrainer(config, gpu_id=gpu_id)
    
    print("\n" + "=" * 80)
    print("🚀 THeGraL-AD Training on WADI Dataset")
    print("=" * 80)
    print(f"📊 Dataset: WADI (Water Distribution System)")
    print(f"📁 Data directory: {config['data_dir']}")
    print(f"📂 Training file: WADI_14days_new.csv (normal data)")
    print(f"📂 Test file: WADI_attackdataLABLE.csv (with attacks)")
    print(f"🔧 Number of features: {config['num_features']}")
    print(f"⏱️  Time window size: {config['look_window']} minutes")
    print(f"🎯 Device: {config['device']}")
    if gpu_id is not None:
        print(f"🎮 GPU ID: {gpu_id}")
    print(f"🏗️  Model: Hidden={config['hidden_dim']}, Heads={config['num_attention_heads']}")
    print(f"📊 Graph: Target edges={config['target_static_edges']}")
    print(f"🎓 Training: Epochs={config['epochs']}, LR={config['learning_rate']}")
    print(f"💾 Save directory: {config['save_dir']}")
    print("=" * 80 + "\n")
    
    try:
        # 开始训练
        results = trainer.train(
            dataset_name='WADI',
            data_dir='./data/datasets'
        )
        
        # 打印结果
        print("\n" + "=" * 80)
        print("✅ Training Completed Successfully!")
        print("=" * 80)
        print(f"📊 Test Results:")
        print(f"   Precision: {results['test_metrics']['precision']:.4f}")
        print(f"   Recall:    {results['test_metrics']['recall']:.4f}")
        print(f"   F1 Score:  {results['test_metrics']['f1']:.4f}")
        print(f"   AUC:       {results['test_metrics']['auc']:.4f}")
        print(f"\n📈 Training Info:")
        print(f"   Best Val F1: {results['best_val_f1']:.4f}")
        print(f"   Total Epochs: {results['total_epochs']}")
        print(f"   Training Time: {results['training_time']:.2f} seconds")
        print(f"\n💾 Output Files:")
        print(f"   Model checkpoint: {config['save_dir']}/checkpoint_best.pt")
        print(f"   Training results: {config['save_dir']}/training_results.json")
        print(f"   Training curves: {config['save_dir']}/training_curves.png")
        print("=" * 80 + "\n")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    import sys
    
    # 检查命令行参数
    quick_test = False
    if len(sys.argv) > 1:
        if sys.argv[1] == 'quick' or sys.argv[1] == 'test':
            quick_test = True
    
    # 运行训练
    results = main(quick_test=quick_test)
    
    if results is not None:
        print("🎉 All done! Check the results in the checkpoints/wadi/ directory.")
    else:
        print("❌ Training failed. Please check the error messages above.")
