# WADI数据集使用指南

## 📋 数据集概述

你的WADI数据集位于 `data/datasets/wadi/` 文件夹下，包含：
- **WADI_14days_new.csv**: 正常数据集（训练数据）
- **WADI_attackdataLABLE.csv**: 异常数据集（测试数据，包含攻击标签）

## 🔍 数据集结构分析

### WADI_14days_new.csv（正常数据）
- 包含127个特征列（传感器和执行器数据）
- 时间戳列：Row, Date, Time
- 无标签列（全部为正常数据）
- 数据采样频率：1分钟/条

### WADI_attackdataLABLE.csv（异常数据）
- 包含127个特征列 + 1个标签列
- 标签列名：`"Attack LABLE (1:No Attack, -1:Attack)"`
- 标签值：1表示正常，-1表示攻击
- 时间戳列：Row, Date, Time

## 🚀 使用现有代码进行实验的完整流程

### 方法一：使用统一数据加载器（推荐）

现有代码已经支持WADI数据集，你只需要按照以下步骤操作：

#### 步骤1：创建WADI训练脚本

创建一个新的训练脚本 `train_wadi.py`：

```python
import torch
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
        'hidden_dim': 128,    # 隐藏层维度
        'time_encoding_dim': 32,
        'num_edge_types': 2,
        'num_attention_heads': 8,
        'ode_hidden_dim': 64,
        'decoder_layers': 2,
        'dropout': 0.15,
        
        # ===================== 编码器配置 =====================
        'use_homogeneous_encoder': True,
        
        # ===================== NCDE配置 =====================
        'use_ode_solver': False,  # 建议先用False测试
        'ode_method': 'euler',
        'ode_rtol': 1e-3,
        'ode_atol': 1e-4,
        
        # ===================== 损失函数配置 =====================
        'lambda1': 1.5,  # 重构损失权重
        'lambda2': 1.0,  # 预测损失权重
        'lambda3': 0.02,  # L2正则化
        'alpha': 0.7,    # 重构误差权重
        'beta': 0.3,     # 预测误差权重
        
        # ===================== 训练配置 =====================
        'epochs': 100,
        'batch_size': 1,
        'learning_rate': 0.001,
        'weight_decay': 1e-5,
        'patience': 20,
        'gradient_clip': 1.0,
        
        # ===================== 系统配置 =====================
        'device': 'cuda',  # 或 'cpu'
        'use_checkpoint': True,
        'save_dir': './checkpoints/wadi',
        'debug': False,
        'num_workers': 0,
        'pin_memory': True,
        'random_seed': 42,
    }
    
    return config


def main():
    """WADI数据集训练主函数"""
    
    # 获取配置
    config = get_wadi_config()
    
    # 创建训练器（可以指定GPU，如gpu_id=0或gpu_id=1）
    trainer = AnomalyDetectionTrainer(config, gpu_id=0)
    
    print("=" * 80)
    print("🚀 THeGraL-AD Training on WADI Dataset")
    print("=" * 80)
    print(f"📊 Dataset: WADI (Water Distribution)")
    print(f"📁 Data directory: {config['data_dir']}")
    print(f"🔧 Features: {config['num_features']}")
    print(f"⏱️  Window size: {config['look_window']}")
    print(f"🎯 Device: {config['device']}")
    print("=" * 80)
    
    # 开始训练
    results = trainer.train(
        dataset_name='WADI',
        data_dir='./data/datasets'
    )
    
    # 打印结果
    print("\n" + "=" * 80)
    print("✅ Training Completed!")
    print("=" * 80)
    print(f"📊 Test Results:")
    print(f"   Precision: {results['test_metrics']['precision']:.4f}")
    print(f"   Recall:    {results['test_metrics']['recall']:.4f}")
    print(f"   F1 Score:  {results['test_metrics']['f1']:.4f}")
    print(f"   AUC:       {results['test_metrics']['auc']:.4f}")
    print(f"⏱️  Training time: {results['training_time']:.2f} seconds")
    print(f"💾 Results saved to: {config['save_dir']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
```

#### 步骤2：运行训练

```bash
# 使用GPU 0
python train_wadi.py

# 或者使用CPU（如果没有GPU）
# 修改配置中的 'device': 'cpu'
```

### 方法二：修改现有trainer.py直接运行

如果你想直接使用现有的trainer.py，可以添加一个WADI训练函数：

```python
# 在trainer.py末尾添加

def main_wadi_training():
    """WADI数据集训练"""
    config = {
        'data_dir': './data/datasets',
        'look_window': 12,
        'stride_window': 6,
        'num_features': 127,
        'hidden_dim': 128,
        'time_encoding_dim': 32,
        'num_attention_heads': 8,
        'use_homogeneous_encoder': True,
        'use_ode_solver': False,
        'epochs': 100,
        'batch_size': 1,
        'learning_rate': 0.001,
        'patience': 20,
        'device': 'cuda',
        'save_dir': './checkpoints/wadi',
        'correlation_threshold': 0.4,
        'target_static_edges': 300,
        'lambda1': 1.5,
        'lambda2': 1.0,
        'alpha': 0.7,
        'beta': 0.3,
        'random_seed': 42,
    }
    
    trainer = AnomalyDetectionTrainer(config, gpu_id=0)
    
    results = trainer.train(
        dataset_name='WADI',
        data_dir='./data/datasets'
    )
    
    print(f"\n✅ WADI Training Completed!")
    print(f"Test F1: {results['test_metrics']['f1']:.4f}")
    print(f"Test AUC: {results['test_metrics']['auc']:.4f}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'wadi':
        main_wadi_training()
    else:
        # 原有的main函数
        main_homogeneous_anomaly_detection_gpu1()
```

然后运行：
```bash
python trainer.py wadi
```

## 📝 数据处理流程说明

现有代码会自动处理WADI数据：

1. **数据加载**：`unified_data_loader.py` 中的 `load_wadi_data()` 函数
   - 自动识别训练文件（WADI_14days_new.csv）
   - 自动识别测试文件（WADI_attackdataLABLE.csv）
   - 自动解析标签列

2. **数据预处理**：
   - 移除时间戳列（Row, Date, Time）
   - 提取标签列（"Attack LABLE (1:No Attack, -1:Attack)"）
   - 将标签转换为0/1格式（-1→1表示异常，1→0表示正常）
   - 处理缺失值
   - 特征标准化

3. **数据分割**：
   - 训练集：WADI_14days_new.csv（全部正常数据）
   - 测试集：WADI_attackdataLABLE.csv（包含攻击数据）
   - 验证集：从训练集中分割

4. **图构建**：
   - 基于特征相关性构建静态图
   - 创建时序边
   - 生成动态图结构

## ⚙️ 关键配置参数说明

### 数据相关
- `look_window`: 时间窗口大小，建议12-24（对应12-24分钟）
- `stride_window`: 滑动步长，建议为window的1/2
- `num_features`: 127（WADI数据集特征数）

### 模型相关
- `hidden_dim`: 隐藏层维度，建议128或256
- `num_attention_heads`: 注意力头数，hidden_dim必须能被它整除
- `use_ode_solver`: 是否使用ODE求解器，建议先设为False测试

### 训练相关
- `epochs`: 训练轮数，建议50-100
- `learning_rate`: 学习率，建议0.0005-0.001
- `patience`: 早停耐心值，建议15-30

### 图构建相关
- `correlation_threshold`: 相关性阈值，0.3-0.5
- `target_static_edges`: 目标边数，WADI建议250-400

## 🔧 常见问题解决

### 问题1：内存不足
**解决方案**：
- 减小 `hidden_dim`（如128→96）
- 减小 `look_window`（如12→8）
- 减小 `target_static_edges`（如300→200）
- 设置 `use_checkpoint=True`

### 问题2：训练不收敛
**解决方案**：
- 降低学习率（如0.001→0.0005）
- 增加 `gradient_clip`（如1.0→0.5）
- 调整损失权重 `lambda1`, `lambda2`

### 问题3：标签格式错误
**解决方案**：
代码已自动处理WADI的标签格式（-1/1 → 1/0），无需手动修改

### 问题4：特征数量不匹配
**解决方案**：
确保配置中 `num_features=127`，代码会自动验证

## 📊 预期结果

WADI数据集的典型性能指标：
- F1 Score: 0.70-0.85
- AUC: 0.75-0.90
- Precision: 0.65-0.80
- Recall: 0.70-0.85

训练时间（取决于硬件）：
- GPU: 30-60分钟
- CPU: 2-4小时

## 💾 输出文件

训练完成后，在 `checkpoints/wadi/` 目录下会生成：
- `checkpoint_best.pt`: 最佳模型权重
- `training_results.json`: 训练结果（JSON格式）
- `training_curves.png`: 训练曲线图

## 🎯 下一步建议

1. **首次运行**：使用默认配置，观察训练过程
2. **参数调优**：根据结果调整超参数
3. **对比实验**：尝试不同的配置组合
4. **结果分析**：查看训练曲线和测试指标

## 📚 相关文件

- `data/unified_data_loader.py`: 数据加载逻辑
- `trainer.py`: 训练器实现
- `configs/default_config.yaml`: 默认配置参考
