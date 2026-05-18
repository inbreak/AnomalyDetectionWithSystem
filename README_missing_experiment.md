# 数据缺失条件下实验说明

本说明对应论文第三章“数据缺失条件下的对比实验”。

## 对应论文设定

- 数据集：`SWAT`、`WADI`、`ICAD`
- 缺失率：`20%`、`40%`、`60%`
- 缺失方式：随机删除数据点
- 指标：`Precision`、`Recall`、`F1`
- 本仓库当前可直接运行的模型：`THeGraL-AD`

说明：
- 论文表 3.5 中还包含 `USAD` 与 `Anomaly Transformer`，但当前仓库没有这两个基线的可运行实现，因此本次补全的主体流程以 `THeGraL-AD` 为主。
- 若后续补入基线代码，可复用相同结果目录和汇总逻辑。

## 新增入口

- 运行脚本：[run_missing_experiment.py](/home/gxx/home/gxx/paper/THeGraL-AD/run_missing_experiment.py)
- 批量脚本：[scripts/run_all_missing_experiments.sh](/home/gxx/home/gxx/paper/THeGraL-AD/scripts/run_all_missing_experiments.sh)
- 配置文件：[configs/missing_experiment.yaml](/home/gxx/home/gxx/paper/THeGraL-AD/configs/missing_experiment.yaml)
- 汇总脚本：[summarize_missing_results.py](/home/gxx/home/gxx/paper/THeGraL-AD/summarize_missing_results.py)
- 训练工具：[experiments/missing_experiment_utils.py](/home/gxx/home/gxx/paper/THeGraL-AD/experiments/missing_experiment_utils.py)

## 缺失数据如何生成

- 缺失是在预处理后的时间窗口级别生成。
- 每个窗口按照固定随机种子随机删除指定比例的数据点。
- 生成 `missing_mask`：
  - `1` 表示观测到
  - `0` 表示缺失
- 为了保证当前模型可训练，缺失点会按配置中的 `missing_fill_strategy=zero` 回填为 `0`。
- 同时保留：
  - `complete_node_features`
  - `missing_mask`
  - `missing_metadata`

## 运行单个实验

```bash
python run_missing_experiment.py --dataset ICAD --missing_rate 0.2 --model thegral_ad
```

## 运行全部缺失率实验

```bash
python run_missing_experiment.py --all --model thegral_ad
```

或直接执行：

```bash
bash scripts/run_all_missing_experiments.sh
```

## 快速测试

```bash
python run_missing_experiment.py --dataset ICAD --missing_rate 0.2 --model thegral_ad --quick_test
```

或：

```bash
python run_missing_experiment.py --all --model thegral_ad --quick_test
```

## 保存缺失数据缓存

```bash
python run_missing_experiment.py --dataset ICAD --missing_rate 0.2 --model thegral_ad --save_missing_data
```

再次运行并复用缓存：

```bash
python run_missing_experiment.py --dataset ICAD --missing_rate 0.2 --model thegral_ad --use_existing_missing_data
```

## 跳过已有结果

```bash
python run_missing_experiment.py --all --model thegral_ad --skip_existing
```

## 结果保存位置

统一保存在：

```text
results/missing_experiments/
```

每组实验会生成：

- `run.log`
- `config.json`
- `training_results.json`
- `summary_row.json`
- `training_curves.png`
- `processed_missing_data.pt`（仅在启用 `--save_missing_data` 时保存）

## 汇总结果

运行：

```bash
python summarize_missing_results.py
```

会生成：

```text
results/missing_experiments/missing_experiment_summary.csv
results/missing_experiments/table3_5_long_format.csv
results/missing_experiments/table3_5_latest_runs.csv
results/missing_experiments/table3_5_mean_runs.csv
results/missing_experiments/table3_5_precision_pivot.csv
results/missing_experiments/table3_5_recall_pivot.csv
results/missing_experiments/table3_5_f1_pivot.csv
results/missing_experiments/table3_5_summary.md
```

说明：

- `table3_5_long_format.csv`：保留全部原始实验记录
- `table3_5_latest_runs.csv`：同一数据集/缺失率/模型只保留最新一次结果
- `table3_5_mean_runs.csv`：同一数据集/缺失率/模型按多次运行求均值

## 已知限制

- 当前仓库缺少论文对比基线 `USAD` 和 `Anomaly Transformer` 的可运行实现。
- 当前仓库的 `SWAT`、`ICAD` 数据资产与论文正文规模不完全一致，因此该流程优先保证“论文设定一致的缺失实验主流程可运行”，而不是直接保证复现实验数值与论文完全一致。
