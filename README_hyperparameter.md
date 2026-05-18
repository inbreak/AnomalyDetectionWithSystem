# 第三章超参数分析说明

本说明对应论文第三章图 3.4 的超参数敏感性分析。

## 论文对应参数

- `look_window`：滑动窗口长度
  - 论文候选值：`[20, 40, 60, 80, 100, 200]`
- `gamma`：温度系数
  - 当前实现映射为 `attention_temperature`
  - 论文候选值：`[0.01, 0.05, 0.1, 0.5, 1, 2]`

## 运行单个参数分析

```bash
python run_hyperparameter_analysis.py --dataset ICAD --param gamma
python run_hyperparameter_analysis.py --dataset ICAD --param look_window
```

指定自定义取值：

```bash
python run_hyperparameter_analysis.py --dataset ICAD --param gamma --values 0.01,0.1,0.5
```

## 运行全部参数分析

```bash
python run_hyperparameter_analysis.py --all
```

## 快速测试

```bash
python run_hyperparameter_analysis.py --quick_test
```

默认 quick test 会运行：

- `ICAD + gamma=0.01`
- `ICAD + gamma=0.1`

## 结果目录

```text
results/hyperparameter/
```

每组实验会生成：

- `run.log`
- `config.json`
- `training_results.json`
- `summary_row.json`
- `training_curves.png`

## 汇总与可视化

```bash
python summarize_hyperparameter_results.py
python plot_hyperparameter_results.py
```

会生成：

- `results/hyperparameter/hyperparameter_summary.csv`
- `results/hyperparameter/hyperparameter_latest_runs.csv`
- `results/hyperparameter/best_hyperparameters.json`
- `results/hyperparameter/figures/*.png`
