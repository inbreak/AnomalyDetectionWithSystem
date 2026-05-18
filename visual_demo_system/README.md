# 产业链风险因素时序数据异常识别与预测可视化系统

## 系统用途

这是一个面向毕业论文展示与答辩演示的轻量级可视化原型系统，用来把第三章“异常识别”和第四章“异常预测”串成一条完整流程：

`数据输入 → 时间窗口划分 → 图构建 → 第三章异常节点识别 → 第四章异常演化预测 → 结果解释`

## 与论文第三章、第四章的对应关系

- 第三章对应当前项目 `/home/gxx/home/gxx/paper/THeGraL-AD`
  - 复用真实数据预处理、窗口划分、静态图/窗口图构建和异常识别主链
- 第四章对应 `/home/gxx/GraduationThesis`
  - 复用 `stnh/data/event_builder.py` 的连续时间事件构造思路
  - 保留 `STNH` 预测接口

## 当前真实接入情况

### 已接入真实代码的模块

- 数据集扫描与真实数据加载
- 第三章窗口划分与图构建
- 第三章异常识别代码主链
- 第四章事件构造接口
- 第四章 `ICAD` 真实 `STNH` checkpoint 推理

### 当前为 demo fallback 的模块

- 第三章异常识别在非 `ICAD + look_window=6 + stride_window=3` 条件下默认回退为 demo 评分
- 第四章在非 `ICAD` 数据集上默认回退为 demo 预测

### 关于第三章真实模式的说明

当前仓库内存在一个与现有代码兼容的 `ICAD` quick-test checkpoint：

- `/home/gxx/home/gxx/paper/THeGraL-AD/results/ablation/icad/full/seed_42/checkpoint_best.pt`

系统会在 `ICAD + look_window=6 + stride_window=3` 时优先尝试加载它。这个权重来自当前仓库中的实验产物，**不是论文最终定稿时的正式权重**，因此系统会在界面中明确标注为“当前仓库兼容 checkpoint”。

### 关于第四章真实模式的说明

系统当前已接入本地 `ICAD STNH` checkpoint：

- `/home/gxx/GraduationThesis/ablation_experiments/results/quick_test_20260517_175300/icad/full/checkpoint.pt`

这个权重来自第四章 `ICAD` quick-test / ablation 流程中的 `full` 组，系统会在 `ICAD` 数据集下优先加载它进行：

- 下一高风险节点预测
- 下一异常发生时间预测
- 历史源节点溯源解释

说明：

- 这是**真实第四章代码 + 真实本地权重**的推理链路
- 但它仍然属于当前仓库保留的实验权重，**不是论文最终定稿时的正式发布权重**

## 系统整体流程

1. 从当前项目读取 `ICAD / SWAT / WADI` 数据
2. 通过第三章现有预处理代码构造窗口和图
3. 在当前窗口内输出异常节点和异常分数
4. 将历史窗口的异常分数序列转换为第四章事件输入
5. 给出未来若干窗口的风险演化预测
6. 可视化显示图结构、异常结果、预测曲线和解释文本

## 目录结构

```text
visual_demo_system/
├── README.md
├── app.py
├── pipeline.py
├── requirements_demo.txt
├── configs/
│   └── demo_config.yaml
├── data_adapters/
├── graph_builder/
├── chapter3_adapter/
├── chapter4_adapter/
├── visualization/
├── outputs/
└── scripts/
    ├── run_demo.sh
    ├── quick_test.sh
    └── quick_test.py
```

## 依赖安装方式

建议在当前项目已有环境中安装演示所需的轻量依赖：

```bash
cd /home/gxx/home/gxx/paper/THeGraL-AD
pip install -r visual_demo_system/requirements_demo.txt
```

说明：

- `torch`、`numpy` 等核心依赖默认复用当前项目环境
- `Streamlit` 是本系统额外需要的主要前端依赖

## 如何启动系统

```bash
cd /home/gxx/home/gxx/paper/THeGraL-AD/visual_demo_system
streamlit run app.py
```

或者：

```bash
bash /home/gxx/home/gxx/paper/THeGraL-AD/visual_demo_system/scripts/run_demo.sh
```

## 如何运行快速测试

```bash
bash /home/gxx/home/gxx/paper/THeGraL-AD/visual_demo_system/scripts/quick_test.sh
```

快速测试会验证：

- 数据加载
- 时间窗口划分
- 图构建
- 第三章异常分数输出
- 第四章预测输出
- 结果文件保存

## 如何切换真实模式和 demo 模式

界面左侧可切换：

- 第三章模式：`auto / real / demo`
- 第四章模式：`auto / real / demo`

当前策略：

- `auto`
  - 第三章在可用时优先走当前仓库兼容 checkpoint
  - 第四章默认走 demo fallback
- `real`
  - 强制尝试真实链路
- `demo`
  - 直接使用演示逻辑

## 输入数据格式要求

系统当前优先支持项目内已有数据：

- `/home/gxx/home/gxx/paper/THeGraL-AD/data/datasets/icad/dataSet.csv`
- `/home/gxx/home/gxx/paper/THeGraL-AD/data/datasets/wadi/...`
- `/home/gxx/home/gxx/paper/THeGraL-AD/data/raw/SWaT_Dataset.*`

其中第四章演示主线优先围绕 `ICAD`。

## 输出结果保存路径

每次运行会保存到：

- `/home/gxx/home/gxx/paper/THeGraL-AD/visual_demo_system/outputs/runs/<timestamp>/`

包含：

- `pipeline_summary.json`
- `chapter3_snapshot.json`
- `chapter4_snapshot.json`

## 后续如何替换为真实模型或真实权重

### 第三章

如果你后续整理出与当前代码完全兼容的正式论文权重，只需要在：

- `visual_demo_system/configs/demo_config.yaml`

中更新 `chapter3.compatible_checkpoint.path` 即可。

### 第四章

如果你后续想替换成新的 `ICAD STNH` 权重，可在：

- `visual_demo_system/configs/demo_config.yaml`

中更新 `chapter4.icad_checkpoint` 即可。系统现在已经具备真实加载分支。
