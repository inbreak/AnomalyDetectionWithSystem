# .gitignore 优化说明

## 优化概述

针对 THeGraL-AD 项目的特点，对 `.gitignore` 文件进行了全面优化，确保只提交必要的源代码和配置文件，避免提交大型数据文件、模型检查点和临时生成文件。

---

## 主要优化内容

### 1. Python 相关文件 ✅

**新增内容**:
- `*.so` - 编译的扩展模块
- `.coverage*` - 测试覆盖率报告
- `htmlcov/` - HTML格式的覆盖率报告
- `.tox/`, `.nox/` - 测试环境

**原因**: 这些是 Python 项目的标准忽略项，避免提交编译产物和测试报告。

---

### 2. 虚拟环境 ✅

**新增内容**:
- `ENV/` - 大写的环境目录
- `env.bak/`, `venv.bak/` - 备份的虚拟环境

**原因**: 虚拟环境可能有多种命名方式，全面覆盖避免误提交。

---

### 3. IDE 和编辑器 ✅

**新增内容**:
- `.idea/` - PyCharm/IntelliJ IDEA
- `*.swp`, `*.swo`, `*~` - Vim 临时文件
- `.DS_Store` - macOS 系统文件
- `.kiro/` - Kiro IDE 配置

**原因**: 不同开发者可能使用不同的 IDE，避免提交个人配置。

---

### 4. 数据文件（重要优化）🔥

**优化策略**:
```
忽略：
- data/datasets/          # 原始数据集（可能几GB）
- data/raw/*.csv          # CSV 数据文件
- data/raw/*.xlsx         # Excel 数据文件
- data/raw/*.npy          # NumPy 数组文件
- data/processed/         # 处理后的数据

保留：
- data/datasets/.gitkeep  # 保留目录结构
- data/raw/.gitkeep       # 保留目录结构
- data/datasets/README.md # 数据集说明文档
```

**原因**: 
- 数据集文件通常很大（ICAD、SWaT、WADI 数据可能几百MB到几GB）
- 数据集应该通过其他方式分发（云存储、数据仓库）
- 保留目录结构方便新用户理解项目组织

---

### 5. 模型检查点（重要优化）🔥

**优化策略**:
```
忽略：
- checkpoints/            # 所有检查点目录
- *.pt, *.pth            # PyTorch 模型文件
- *.ckpt                 # 检查点文件
- *.h5                   # Keras/TensorFlow 模型
- *.pkl, *.pickle        # Python 序列化文件

保留：
- checkpoints/.gitkeep   # 保留目录结构
- checkpoints/README.md  # 检查点说明文档
```

**原因**:
- 训练好的模型文件通常很大（几十MB到几GB）
- 模型应该通过模型仓库或云存储分发
- 每次训练都会生成新的检查点，不适合版本控制

---

### 6. 可视化和结果文件（新增）🆕

**忽略内容**:
```
# 生成的图片
*_demo.png
*_analysis.png
*_curves.png
*_evolution.png
*_network.png
*_matrix.png

# 具体文件
anomaly_scoring_analysis.png
icad_network_evolution.png
integrated_anomaly_detection_demo.png
kde_thresholder_demo.png
ncde_evolution_demo.png
network_evolution.png
spatial_adjacency_matrix.png
static_network.png

# JSON 结果
*_results.json
*_test_results.json
cuda_memory_test_results.json
```

**原因**:
- 这些是运行 demo 和测试时自动生成的
- 每次运行可能产生不同的结果
- 不应该作为源代码的一部分提交
- 如需保留示例图片，应放在 `docs/` 或 `assets/` 目录

---

### 7. 任务总结文档（新增）🆕

**忽略内容**:
```
TASK_*_COMPLETION_SUMMARY.md
```

**原因**:
- 这些是临时的任务完成记录
- 项目根目录发现了多个这样的文件：
  - TASK_7_2_COMPLETION_SUMMARY.md
  - TASK_9_1_COMPLETION_SUMMARY.md
  - TASK_10_1_COMPLETION_SUMMARY.md
  - TASK_11_1_COMPLETION_SUMMARY.md
- 如果需要保留，应该移到 `docs/tasks/` 目录

---

### 8. Jupyter Notebook（新增）🆕

**优化策略**:
```
忽略：
- .ipynb_checkpoints/    # Notebook 检查点
- *.ipynb                # 所有 notebook 文件

保留：
- !examples/**/*.ipynb   # 示例 notebook
- !tutorials/**/*.ipynb  # 教程 notebook
```

**原因**:
- Notebook 文件包含输出结果，会频繁变化
- 如果有教学用的 notebook，应放在专门的目录

---

### 9. 环境变量和配置（新增）🆕

**忽略内容**:
```
.env
.env.local
.env.*.local
```

**原因**:
- 环境变量文件可能包含敏感信息（API密钥、数据库密码）
- 不应该提交到公开仓库

---

### 10. 日志文件 ✅

**优化内容**:
```
*.log
logs/
*.log.*
```

**原因**: 日志文件是运行时生成的，不应该提交。

---

## 目录结构保留策略

为了让新用户克隆项目后能看到完整的目录结构，添加了 `.gitkeep` 文件：

```
data/
├── datasets/.gitkeep      ← 保留此目录
├── processed/.gitkeep     ← 保留此目录
└── raw/.gitkeep           ← 保留此目录

checkpoints/.gitkeep       ← 保留此目录
outputs/.gitkeep           ← 保留此目录
```

---

## 应该提交的文件

### ✅ 必须提交
- 所有 `.py` 源代码文件
- `requirements.txt` - 依赖列表
- `README.md` - 项目说明
- `configs/*.yaml` - 配置文件
- `.gitignore` - 本文件
- `pytest.ini` - 测试配置

### ✅ 建议提交
- `docs/` - 文档目录
- `tests/` - 测试代码
- `examples/` - 示例代码
- `.gitkeep` - 目录占位文件

### ❌ 不应提交
- 数据集文件（`data/datasets/`, `data/raw/*.csv`）
- 模型检查点（`checkpoints/`, `*.pt`）
- 生成的图片（`*_demo.png`, `*_analysis.png`）
- 临时文件（`*.log`, `*.tmp`）
- IDE 配置（`.vscode/`, `.idea/`）
- 虚拟环境（`venv/`, `.venv/`）

---

## 清理已提交的文件

如果之前已经提交了不应该提交的文件，可以使用以下命令清理：

```bash
# 1. 清理缓存中的大文件
git rm -r --cached data/datasets/
git rm -r --cached checkpoints/
git rm -r --cached outputs/
git rm --cached *.png
git rm --cached *_results.json
git rm --cached TASK_*_COMPLETION_SUMMARY.md

# 2. 提交清理
git commit -m "chore: 清理不应提交的大文件和临时文件"

# 3. 如果需要清理历史记录（可选，谨慎使用）
# git filter-branch --force --index-filter \
#   "git rm -r --cached --ignore-unmatch data/datasets/" \
#   --prune-empty --tag-name-filter cat -- --all
```

---

## 数据集管理建议

### 方案 1: 使用 Git LFS（推荐小型数据集）
```bash
git lfs install
git lfs track "data/datasets/*.csv"
git lfs track "*.pt"
```

### 方案 2: 云存储（推荐大型数据集）
- 将数据集上传到云存储（Google Drive、AWS S3、阿里云OSS）
- 在 `data/datasets/README.md` 中提供下载链接
- 提供下载脚本 `scripts/download_data.sh`

### 方案 3: DVC（Data Version Control）
```bash
dvc init
dvc add data/datasets/
dvc remote add -d storage s3://mybucket/dvcstore
dvc push
```

---

## 检查当前状态

运行以下命令检查哪些文件会被提交：

```bash
# 查看未跟踪的文件
git status

# 查看被忽略的文件
git status --ignored

# 检查特定文件是否被忽略
git check-ignore -v data/datasets/icad/dataSet.csv
git check-ignore -v checkpoints/checkpoint_best.pt
```

---

## 总结

### 优化前的问题
- 缺少对生成文件的忽略（图片、JSON结果）
- 缺少对临时文档的忽略（TASK_*_COMPLETION_SUMMARY.md）
- 缺少对 Notebook 的处理
- 缺少对环境变量文件的保护
- 没有保留目录结构的机制

### 优化后的改进
- ✅ 全面覆盖 Python 项目的标准忽略项
- ✅ 针对深度学习项目的特殊需求（模型、数据集）
- ✅ 保护敏感信息（环境变量）
- ✅ 保留必要的目录结构（.gitkeep）
- ✅ 清晰的分类和注释
- ✅ 灵活的例外规则（!docs/**/*.png）

### 预期效果
- 仓库大小显著减小（从可能的几GB降到几MB）
- 克隆速度大幅提升
- 避免提交敏感信息
- 保持代码仓库的整洁
- 新用户能看到完整的项目结构

---

**优化日期**: 2026-02-25  
**适用项目**: THeGraL-AD (时空异构图神经网络异常检测)
