# WADI数据集实验快速开始指南

## 🎯 目标
使用THeGraL-AD模型在WADI水处理系统数据集上进行异常检测实验

## 📦 数据集信息
- **位置**: `data/datasets/wadi/`
- **训练数据**: `WADI_14days_new.csv` (正常数据，14天)
- **测试数据**: `WADI_attackdataLABLE.csv` (包含攻击标签)
- **特征数量**: 127个传感器和执行器特征
- **标签格式**: 1=正常, -1=攻击

## 🚀 三步开始实验

### 步骤1: 快速测试（验证代码可运行）

```bash
# 快速测试模式（10个epoch，小模型）
python train_wadi_simple.py quick
```

这会运行一个快速测试，确保：
- 数据加载正常
- 模型构建成功
- 训练流程无误

预计时间：5-10分钟（GPU）或 20-30分钟（CPU）

### 步骤2: 完整训练

```bash
# 完整训练模式（100个epoch，完整模型）
python train_wadi_simple.py
```

预计时间：30-60分钟（GPU）或 2-4小时（CPU）

### 步骤3: 查看结果

训练完成后，结果保存在 `checkpoints/wadi/` 目录：

```bash
# 查看训练结果
cat checkpoints/wadi/training_results.json

# 查看训练曲线
# 打开 checkpoints/wadi/training_curves.png
```

## 📊 预期性能指标

WADI数据集的典型表现：
- **F1 Score**: 0.70 - 0.85
- **AUC**: 0.75 - 0.90
- **Precision**: 0.65 - 0.80
- **Recall**: 0.70 - 0.85

## ⚙️ 配置说明

### 默认配置（train_wadi.py）

```python
{
    'num_features': 127,      # WADI特征数
    'hidden_dim': 128,        # 模型隐藏层维度
    'look_window': 12,        # 12分钟时间窗口
    'epochs': 100,            # 训练轮数
    'learning_rate': 0.001,   # 学习率
    'target_static_edges': 300,  # 图边数
    'use_ode_solver': False,  # ODE求解器（建议先关闭）
}
```

### 如何修改配置

编辑 `train_wadi_simple.py` 中的 `get_wadi_config()` 函数：

```python
def get_wadi_config(quick_test=False):
    config = {
        # 修改这里的参数
        'epochs': 50,  # 例如：减少训练轮数
        'hidden_dim': 96,  # 例如：减小模型大小（节省内存）
        # ...
    }
    return config
```

## 🔧 常见问题

### Q1: 内存不足 (CUDA out of memory)

**解决方案**：
```python
# 在 get_wadi_config() 中修改：
'hidden_dim': 96,  # 从128减到96
'look_window': 8,  # 从12减到8
'target_static_edges': 200,  # 从300减到200
```

### Q2: 训练速度太慢

**解决方案**：
```python
# 减少训练轮数和窗口大小
'epochs': 50,
'look_window': 8,
'stride_window': 4,
```

### Q3: 没有GPU

**解决方案**：
代码会自动检测并使用CPU，但训练会较慢。建议使用快速测试模式：
```bash
python train_wadi_simple.py quick
```

### Q4: 找不到数据文件

**检查**：
```bash
# 确认文件存在
ls -lh data/datasets/wadi/

# 应该看到：
# WADI_14days_new.csv
# WADI_attackdataLABLE.csv
```

## 📈 训练过程监控

训练时会显示：
```
Epoch   1/100: Train Loss: 0.5234, Val Loss: 0.4567, Val F1: 0.6543, Val AUC: 0.7234
Epoch   2/100: Train Loss: 0.4123, Val Loss: 0.3987, Val F1: 0.7012, Val AUC: 0.7654
...
💾 New best model saved (F1: 0.7543)
```

关键指标：
- **Train Loss**: 应该逐渐下降
- **Val F1**: 应该逐渐上升
- **Val AUC**: 应该逐渐上升
- 当Val F1不再提升时，会触发早停

## 💾 输出文件说明

### checkpoint_best.pt
- 最佳模型权重
- 可用于后续推理和评估

### training_results.json
- 完整的训练结果
- 包含所有超参数和性能指标

### training_curves.png
- 训练损失曲线
- 验证F1分数曲线

## 🎓 进阶使用

### 1. 使用特定GPU

```python
# 在 train_wadi_simple.py 的 main() 函数中修改：
gpu_id = 1  # 使用GPU 1
trainer = WADITrainer(config, gpu_id=gpu_id)
```

### 2. 启用ODE求解器

```python
# 在 get_wadi_config() 中：
'use_ode_solver': True,  # 启用ODE（可能提升性能但更慢）
```

### 3. 调整图构建参数

```python
'correlation_threshold': 0.3,  # 降低阈值，增加边
'target_static_edges': 400,    # 增加目标边数
```

### 4. 修改损失权重

```python
'lambda1': 2.0,  # 增加重构损失权重
'lambda2': 0.5,  # 减少预测损失权重
'alpha': 0.8,    # 更重视重构
```

## 📚 相关文档

- **详细指南**: `WADI数据集使用指南.md`
- **数据加载器**: `data/unified_data_loader.py`
- **训练器**: `trainer.py`
- **模型定义**: `models/thegral_ad.py`

## 🆘 获取帮助

如果遇到问题：
1. 查看 `WADI数据集使用指南.md` 的常见问题部分
2. 检查训练日志中的错误信息
3. 尝试快速测试模式验证基本功能

## ✅ 检查清单

开始实验前确认：
- [ ] 数据文件存在于 `data/datasets/wadi/`
- [ ] Python环境已安装所需依赖
- [ ] GPU可用（可选，CPU也可以）
- [ ] 有足够的磁盘空间保存模型（约1GB）

开始实验！🚀
