# 第三章消融实验说明

本说明对应论文第三章表 3.6 的消融实验。

## 论文对应关系

- 完整模型：`THeGraL-AD`
- `h_minus`：`THeGraL-AD_h-`
  - 将时序异构图替换为时序同质图
  - 当前实现：统一节点类型，并关闭语义级异构关系聚合
- `c_minus`：`THeGraL-AD_c-`
  - 将 `NCDE` 替换为 `TCN`

## 运行单个实验

```bash
python run_ablation.py --dataset ICAD --variant full
python run_ablation.py --dataset ICAD --variant h_minus
python run_ablation.py --dataset ICAD --variant c_minus
```

## 运行全部实验

```bash
python run_ablation.py --all
```

## 快速测试

```bash
python run_ablation.py --quick_test
```

默认 quick test 会运行：

- `ICAD + full`
- `ICAD + c_minus`

## 结果目录

```text
results/ablation/
```

每组实验会生成：

- `run.log`
- `config.json`
- `training_results.json`
- `summary_row.json`
- `training_curves.png`

## 汇总

```bash
python summarize_ablation_results.py
```

会生成：

- `results/ablation/ablation_summary.csv`
- `results/ablation/table3_6_latest_runs.csv`
- `results/ablation/table3_6_f1_pivot.csv`
- `results/ablation/table3_6_summary.md`
