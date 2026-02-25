# THeGraL-AD 项目执行流程总结

## 项目概述

**THeGraL-AD** (Temporal Heterogeneous Graph Learning for Anomaly Detection) 是一个基于时空异构图神经网络的工业供应链异常检测系统。该项目专注于工业控制系统（ICS）和供应链数据的异常检测，特别针对ICAD（工业供应链）、SWaT（安全水处理）和WADI（水分配）等数据集。

### 核心特点
- 时空图神经网络架构
- 支持异构和同构编码器
- 双路径学习（重构 + 预测）
- 增强的异常注入机制
- 自适应图构建策略
- 支持GPU加速训练

---

## 完整执行流程

### 阶段一：数据加载 (Data Loading)

**负责模块**: `data/data_loader.py` - `THeGraLDataLoader`

**主要功能**:
1. **多数据集支持**
   - ICAD: CSV格式的工业供应链数据
   - SWaT: 预处理的.npy格式水处理数据
   - WADI: 预处理的.npy格式水分配数据

2. **数据加载流程**:
   ```
   原始数据文件 → 读取CSV/NPY → 分离特征和标签 → 返回字典格式
   ```

3. **输出格式**:
   ```python
   {
       'dataset_type': 'single' | 'split' | 'enhanced_split',
       'data': 原始数据矩阵,
       'labels': 异常标签,
       'feature_names': 特征名称列表
   }
   ```

**关键代码位置**: `load_dataset()` 方法

---

### 阶段二：异常注入 (Anomaly Injection)

**负责模块**: `anomaly_injector.py` - `prepare_enhanced_labeled_dataset()`

**主要功能**:
1. **数据集划分**
   - 训练集: 60% (含2%污染异常)
   - 验证集: 20% (含8%异常)
   - 测试集: 20% (含8%异常)

2. **异常类型** (针对ICAD供应链数据):
   - `cost_spike`: 成本突增
   - `efficiency_drop`: 效率下降
   - `supply_disruption`: 供应中断
   - `quality_degradation`: 质量退化
   - `demand_surge`: 需求激增
   - `logistics_delay`: 物流延迟

3. **时序传播机制**:
   ```
   异常点 → 时序扩散(±3步) → 影响相关特征 → 生成异常标签
   ```

4. **输出格式**:
   ```python
   {
       'train_data': 训练数据,
       'train_labels': 训练标签,
       'val_data': 验证数据,
       'val_labels': 验证标签,
       'test_data': 测试数据,
       'test_labels': 测试标签,
       'feature_names': 特征名称
   }
   ```

**关键参数**:
- `anomaly_ratio`: 0.08 (验证/测试集异常比例)
- `contamination_ratio`: 0.02 (训练集污染比例)
- `temporal_spread`: 3 (时序传播范围)

---

### 阶段三：数据预处理 (Data Preprocessing)

**负责模块**: `data/preprocessor.py` - `THeGraLDataProcessor`

#### 3.1 数据标准化
```
原始数据 → 处理NaN值 → StandardScaler/MinMaxScaler → 标准化数据
```

#### 3.2 静态图构建

**方法选择优先级**:
1. **精确边数控制** (`target_static_edges` 配置)
2. **多层次图** (`use_multilevel_graph=True`)
3. **自适应阈值** (`use_adaptive_threshold=True`)
4. **原始相关性方法**

**图构建流程**:
```
数据矩阵 → 计算相关系数矩阵 → 选择Top-K边 → 构建邻接矩阵
         ↓
    (可选) 互信息计算
         ↓
    (可选) 因果关系边
         ↓
    去重 + 排序 → 最终静态图
```

**输出**:
- `edge_index`: [2, num_edges] 边索引
- `edge_weights`: [num_edges] 边权重

**图质量评估指标**:
- 连通分量数量
- 最大连通分量大小
- 平均节点度
- 连通性百分比
- 质量评分 (0-100)

#### 3.3 时间窗口创建

**滑动窗口机制**:
```
时间序列数据 → 滑动窗口切分 → 多个时间窗口
参数: look_window=12, stride_window=6
```

**每个窗口包含**:
```python
{
    'node_features': [T, N],  # T个时间步，N个节点特征
    'labels': [T],            # 时间步标签
    'timestamps': [T],        # 归一化时间戳
    'window_id': int,         # 窗口ID
    'start_idx': int,         # 起始索引
    'end_idx': int            # 结束索引
}
```

#### 3.4 时间边构建

**两类时间边**:

1. **自时间边 (Self-temporal edges)**:
   ```
   节点i(t) → 节点i(t+1)
   权重 = exp(-decay_param × Δt)
   ```

2. **邻居时间边 (Neighbor-temporal edges)**:
   ```
   节点i(t) → 节点j(t+1)  (如果i-j在静态图中相连)
   权重 = static_weight × exp(-decay_param × Δt)
   ```

**输出**:
```python
{
    'edge_index': [2, total_temporal_edges],
    'edge_weights': [total_temporal_edges],
    'edge_types': [total_temporal_edges]  # 0=自时间边, 1=邻居时间边
}
```

#### 3.5 双路径标签准备

```python
{
    'reconstruction_target': [T, N],  # 重构目标（原始特征）
    'prediction_target': scalar       # 预测目标（窗口是否异常）
}
```

#### 3.6 数据集划分

```
所有窗口 → 按时间顺序划分 → 训练集/验证集/测试集
```

**最终输出**:
```python
{
    'train': List[窗口],
    'val': List[窗口],
    'test': List[窗口],
    'static_graph': {
        'edge_index': 静态边索引,
        'edge_weights': 静态边权重
    },
    'num_features': 特征数量,
    'graph_quality': 图质量报告,
    'statistics': 统计信息
}
```

---

### 阶段四：模型构建 (Model Building)

**负责模块**: `models/thegral_ad.py` - `THeGraLAD`

#### 4.1 模型架构

```
输入数据
    ↓
[1] 节点编码器 (Encoder)
    - 同构编码器: 所有特征统一处理
    - 异构编码器: 区分连续/离散特征
    ↓
[2] 图注意力层 (Graph Attention)
    - 多头注意力机制
    - 边类型感知
    ↓
[3] 时序处理 (Temporal Processing)
    - NCDE (Neural Controlled Differential Equations)
    - 或 RNN回退机制
    ↓
[4] 双路径解码器 (Dual-Path Decoder)
    ├─ 重构解码器 → 重构特征
    └─ 预测解码器 → 异常预测
    ↓
输出: {重构结果, 预测结果, 隐藏状态}
```

#### 4.2 关键组件

**编码器**:
- 输入: `[B, T, F]` (批次, 时间, 特征)
- 输出: `[B, T, hidden_dim]`

**图注意力**:
- 多头注意力: 8个头
- 边类型嵌入
- 注意力权重归一化

**NCDE处理器**:
- ODE求解器: Euler/RK4
- 时间编码维度: 24
- 支持RNN回退

**解码器**:
- 重构解码器: 2层MLP → 原始特征维度
- 预测解码器: 2层MLP → 1维异常分数

#### 4.3 模型配置

```python
{
    'num_features': 60,
    'hidden_dim': 96,
    'time_encoding_dim': 24,
    'num_edge_types': 2,
    'num_attention_heads': 8,
    'ode_hidden_dim': 48,
    'decoder_layers': 2,
    'dropout': 0.15,
    'use_homogeneous_encoder': True,
    'use_ode_solver': False  # 可选
}
```

---

### 阶段五：损失函数计算 (Loss Computation)

**负责模块**: `trainer.py` - `compute_enhanced_loss()`

#### 5.1 损失组成

**总损失 = 重构损失 + 预测损失 + 检测损失 + 正则化**

```python
total_loss = λ1 × reconstruction_loss 
           + λ2 × prediction_loss 
           + detection_weight × detection_loss
           + λ3 × L2_regularization
```

#### 5.2 各项损失详解

1. **重构损失** (Reconstruction Loss):
   ```
   MSE(重构特征, 原始特征)
   权重: λ1 = 1.5
   ```

2. **预测损失** (Prediction Loss):
   ```
   MSE(预测下一步, 真实下一步)
   权重: λ2 = 1.0
   ```

3. **检测损失** (Detection Loss):
   ```
   BCE(异常分数, 真实标签)
   权重: detection_weight = 1.5
   ```

4. **正则化损失**:
   ```
   L2正则化
   权重: λ3 = 0.02
   ```

#### 5.3 异常分数计算

```
重构误差 = |重构特征 - 原始特征|
预测误差 = |预测特征 - 真实特征|

异常分数 = α × 重构误差 + β × 预测误差
         (α=0.7, β=0.3)

最终分数 = max(时间维度, 特征维度)
```

---

### 阶段六：模型训练 (Model Training)

**负责模块**: `trainer.py` - `AnomalyDetectionTrainer`

#### 6.1 训练循环

```
For epoch in range(epochs):
    ├─ 训练阶段
    │   ├─ 遍历训练批次
    │   │   ├─ 准备批次数据
    │   │   ├─ 前向传播
    │   │   ├─ 计算损失
    │   │   ├─ 反向传播
    │   │   └─ 更新参数
    │   └─ 计算平均训练损失
    │
    ├─ 验证阶段
    │   ├─ 遍历验证批次
    │   │   ├─ 前向传播（无梯度）
    │   │   ├─ 异常检测
    │   │   └─ 收集预测和标签
    │   └─ 计算评估指标
    │
    ├─ 学习率调整
    │   └─ ReduceLROnPlateau(基于F1分数)
    │
    └─ 早停检查
        ├─ 如果F1提升 → 保存最佳模型
        └─ 如果连续patience轮无提升 → 停止训练
```

#### 6.2 训练配置

```python
{
    'epochs': 100,
    'batch_size': 1,
    'learning_rate': 0.0008,
    'weight_decay': 1e-5,
    'patience': 30,
    'gradient_clip': 1.0,
    'optimizer': 'Adam',
    'scheduler': 'ReduceLROnPlateau'
}
```

#### 6.3 GPU支持

- 支持指定GPU ID
- 自动内存管理
- 混合精度训练（可选）
- 定期清理GPU缓存

---

### 阶段七：异常检测 (Anomaly Detection)

**负责模块**: `models/thegral_ad.py` - `detect_anomalies()`

#### 7.1 检测流程

```
输入窗口数据
    ↓
模型前向传播
    ↓
计算重构误差和预测误差
    ↓
组合异常分数
    ↓
自适应阈值计算
    ↓
二值化预测
    ↓
输出: {异常分数, 异常预测, 阈值}
```

#### 7.2 阈值策略

**自适应阈值**:
```python
threshold = mean(scores) + k × std(scores)
k = 2.0 (可调整)
```

**固定阈值**:
```python
threshold = 0.5
```

#### 7.3 输出格式

```python
{
    'anomaly_scores': [B, T, F],      # 异常分数
    'anomaly_predictions': [B, T, F], # 二值预测
    'threshold': float,               # 使用的阈值
    'reconstruction_error': [B, T, F],
    'prediction_error': [B, T, F]
}
```

---

### 阶段八：模型评估 (Model Evaluation)

**负责模块**: `trainer.py` - `evaluate()`

#### 8.1 评估指标

1. **Precision (精确率)**:
   ```
   TP / (TP + FP)
   ```

2. **Recall (召回率)**:
   ```
   TP / (TP + FN)
   ```

3. **F1 Score (F1分数)**:
   ```
   2 × (Precision × Recall) / (Precision + Recall)
   ```

4. **AUC-ROC (ROC曲线下面积)**:
   ```
   基于异常分数和真实标签计算
   ```

#### 8.2 评估流程

```
测试集 → 批次遍历 → 异常检测 → 收集结果 → 计算指标
```

#### 8.3 结果输出

```python
{
    'precision': float,
    'recall': float,
    'f1': float,
    'auc': float
}
```

---

### 阶段九：结果保存 (Results Saving)

**负责模块**: `trainer.py` - `save_checkpoint()`, `save_results()`

#### 9.1 保存内容

**模型检查点** (`checkpoint_best.pt`):
```python
{
    'epoch': 训练轮数,
    'model_state_dict': 模型参数,
    'optimizer_state_dict': 优化器状态,
    'metrics': 评估指标,
    'config': 配置信息,
    'best_val_f1': 最佳F1分数
}
```

**训练结果** (`training_results.json`):
```python
{
    'best_val_f1': 最佳验证F1,
    'test_metrics': 测试集指标,
    'training_time': 训练时间,
    'total_epochs': 总轮数,
    'config': 完整配置,
    'graph_quality': 图质量报告
}
```

**训练曲线** (`training_curves.png`):
- 训练损失曲线
- 验证F1分数曲线

---

## 关键配置参数总结

### 数据配置
```python
'look_window': 12,           # 时间窗口大小
'stride_window': 6,          # 滑动步长
'missing_rate': 0.0,         # 缺失值比例
'train_ratio': 0.6,          # 训练集比例
'val_ratio': 0.2,            # 验证集比例
```

### 异常注入配置
```python
'anomaly_ratio': 0.08,       # 验证/测试集异常比例
'contamination_ratio': 0.02, # 训练集污染比例
'temporal_spread': 3,        # 异常时序传播范围
```

### 图构建配置
```python
'correlation_threshold': 0.4,
'target_static_edges': 250,
'use_multilevel_graph': True,
'use_adaptive_threshold': True,
'decay_param': 0.5,
```

### 模型配置
```python
'hidden_dim': 96,
'time_encoding_dim': 24,
'num_attention_heads': 8,
'dropout': 0.15,
'use_homogeneous_encoder': True,
'use_ode_solver': False,
```

### 训练配置
```python
'epochs': 100,
'batch_size': 1,
'learning_rate': 0.0008,
'patience': 30,
'gradient_clip': 1.0,
```

### 损失权重配置
```python
'lambda1': 1.5,              # 重构损失权重
'lambda2': 1.0,              # 预测损失权重
'lambda3': 0.02,             # 正则化权重
'detection_weight': 1.5,     # 检测损失权重
'alpha': 0.7,                # 重构误差权重
'beta': 0.3,                 # 预测误差权重
```

---

## 执行入口

### 主训练脚本
```bash
# 完整训练（GPU 1）
python trainer.py

# 简化训练（快速测试）
python trainer.py simplified
```

### 训练函数
```python
# 同构编码器训练
main_homogeneous_anomaly_detection_gpu1()

# 简化版训练
main_simplified_anomaly_detection_gpu1()
```

---

## 数据流示意图

```
原始CSV数据
    ↓
[数据加载] → 特征矩阵 + 标签
    ↓
[异常注入] → 训练/验证/测试集 (带标签)
    ↓
[数据标准化] → 归一化数据
    ↓
[静态图构建] → 节点关系图
    ↓
[时间窗口切分] → 多个时间窗口
    ↓
[时间边构建] → 完整时空图
    ↓
[批次准备] → DataLoader
    ↓
[模型训练] → 训练好的模型
    ↓
[异常检测] → 异常分数 + 预测
    ↓
[模型评估] → 性能指标
    ↓
[结果保存] → 检查点 + 报告
```

---

## 项目优势

1. **时空建模**: 同时捕捉空间依赖和时间演化
2. **双路径学习**: 重构和预测互补，提高检测准确性
3. **自适应图构建**: 根据数据特性动态调整图结构
4. **增强异常注入**: 模拟真实工业场景的异常模式
5. **灵活架构**: 支持同构/异构编码器切换
6. **GPU加速**: 支持多GPU训练和推理
7. **完善的评估**: 多维度性能指标和可视化

---

## 适用场景

- 工业控制系统异常检测
- 供应链异常监控
- 水处理系统安全监测
- 时序多变量异常检测
- 图结构数据异常分析

---

**文档版本**: v1.0  
**最后更新**: 2026-02-25
