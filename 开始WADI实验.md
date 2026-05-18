# 🚀 开始WADI实验 - 最终版

## ✅ 问题已解决！

原来的 `train_wadi.py` 有导入依赖问题，现在已经创建了新的简化版脚本。

## 📝 现在请按以下步骤操作：

### 第1步：验证环境（可选）

```bash
python test_imports.py
```

如果看到所有 ✅，说明环境正常。

### 第2步：快速测试（强烈推荐）

```bash
python train_wadi_simple.py quick
```

这会运行一个快速测试（10个epoch），大约需要：
- GPU: 5-10分钟
- CPU: 20-30分钟

### 第3步：查看快速测试结果

快速测试完成后，检查：
```bash
ls -lh checkpoints/wadi/
```

应该看到：
- `checkpoint_best.pt` - 模型权重
- `training_results.json` - 训练结果
- `training_curves.png` - 训练曲线

### 第4步：完整训练（如果快速测试成功）

```bash
python train_wadi_simple.py
```

这会运行完整训练（100个epoch），大约需要：
- GPU: 30-60分钟
- CPU: 2-4小时

## 📊 预期输出

训练过程中你会看到：

```
🚀 Running in QUICK TEST mode

🔄 Loading WADI dataset...
📊 Data loaded:
   Train samples: XXXXX
   Test samples: XXXXX
   Features: 127

🔄 Processing data...
✅ Data processing completed:
   Train windows: XXX
   Val windows: XXX
   Test windows: XXX

🏗️  Building model with 127 features...
📋 Model parameters: X,XXX,XXX

🏃 Training for 10 epochs...

Epoch   1/10: Loss=0.XXXX, Val F1=0.XXXX, Val AUC=0.XXXX, Time=XX.Xs
💾 New best model saved (F1: 0.XXXX)
Epoch   2/10: Loss=0.XXXX, Val F1=0.XXXX, Val AUC=0.XXXX, Time=XX.Xs
...

✅ Training completed in XX.XXs

🧪 Evaluating on test set...

================================================================================
✅ Training Completed!
================================================================================
📊 Test Results:
   Precision: 0.XXXX
   Recall:    0.XXXX
   F1 Score:  0.XXXX
   AUC:       0.XXXX
================================================================================
```

## 🎯 成功标准

快速测试成功的标志：
- ✅ 没有报错
- ✅ 损失逐渐下降
- ✅ F1分数 > 0.5
- ✅ 生成了checkpoint文件

## 🔧 如果遇到问题

### 问题1：CUDA out of memory

**解决方案**：编辑 `train_wadi_simple.py`，在 `get_wadi_config()` 函数中修改：

```python
'hidden_dim': 64,  # 从96减到64
'look_window': 6,  # 从8减到6
```

### 问题2：找不到数据文件

**检查**：
```bash
ls -lh data/datasets/wadi/
```

应该看到：
- WADI_14days_new.csv
- WADI_attackdataLABLE.csv

### 问题3：训练太慢

如果使用CPU训练太慢，可以：
1. 继续使用 `quick` 模式
2. 进一步减小模型：`'hidden_dim': 64, 'look_window': 6`

## 📚 相关文档

- **问题解决说明.md** - 详细解释了为什么要用新脚本
- **WADI_实验快速开始.md** - 完整的使用指南
- **WADI数据集使用指南.md** - 详细的配置说明
- **WADI_实验流程图.md** - 可视化流程

## 🎉 开始实验

现在运行：

```bash
python train_wadi_simple.py quick
```

祝实验顺利！🚀
