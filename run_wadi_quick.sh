#!/bin/bash
# WADI数据集快速测试脚本

echo "🚀 开始WADI数据集实验..."
echo ""
echo "使用原有的trainer.py，但指定WADI数据集"
echo ""

python3 << 'PYTHON_EOF'
import sys
sys.path.insert(0, '.')

# 使用原有的trainer，但修改为WADI
from trainer import get_enhanced_anomaly_detection_config, AnomalyDetectionTrainer

# 获取配置
config = get_enhanced_anomaly_detection_config()

# 修改为WADI配置
config['data_dir'] = './data/datasets'
config['save_dir'] = './checkpoints/wadi_test'
config['epochs'] = 10  # 快速测试
config['patience'] = 5

# 创建训练器
trainer = AnomalyDetectionTrainer(config, gpu_id=0)

print("✅ 配置完成，开始训练...")
print(f"数据目录: {config['data_dir']}")
print(f"保存目录: {config['save_dir']}")

# 使用WADI数据集
try:
    results = trainer.train(
        dataset_name='WADI',
        data_dir='./data/datasets'
    )
    
    print("\n✅ 训练完成！")
    print(f"Test F1: {results['test_metrics']['f1']:.4f}")
    print(f"Test AUC: {results['test_metrics']['auc']:.4f}")
    
except Exception as e:
    print(f"\n❌ 训练失败: {e}")
    import traceback
    traceback.print_exc()

PYTHON_EOF
