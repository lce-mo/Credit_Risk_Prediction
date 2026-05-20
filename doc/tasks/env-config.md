# 环境与配置模块任务

## 模块目标

建立项目的最小运行骨架：目录结构、依赖清单、公共配置和可导入的 `src` 包。该模块完成后，后续模块不再各自硬编码路径、列名和随机种子。

## 输入

- `doc/proposal.md`
- `doc/detailed-design.md`
- 项目根目录

## 输出

- `requirements.txt`
- `src/__init__.py`
- `src/config.py`
- 必要的项目目录：`data/processed/`、`experiments/notes/`、`outputs/models/`、`outputs/predictions/`、`outputs/submissions/`、`outputs/figures/`、`notebooks/`、`src/`

## 最小任务

- [ ] 检查项目根目录下是否已有 `data/`、`doc/`、`experiments/`、`notebooks/`、`outputs/`、`src/`。
- [ ] 创建缺失目录，不移动、不覆盖 `data/raw/` 中的官方文件。
- [ ] 创建 `requirements.txt`，至少包含 `pandas`、`numpy`、`scikit-learn`、`lightgbm`、`matplotlib`、`seaborn`、`jupyter`。
- [ ] 创建 `src/__init__.py`，保证 `src` 可作为包导入。
- [ ] 创建 `src/config.py`，定义项目根路径、原始数据路径、中间产物路径、模型路径、预测路径、提交路径和图表路径。
- [ ] 在 `src/config.py` 中定义核心常量：`TARGET_COL="isDefault"`、`ID_COL="id"`、`DATE_COL="issueDate"`、`RANDOM_SEED=2026`、`N_SPLITS=5`、`METRIC="auc"`。
- [ ] 在 `src/config.py` 中定义原始数据文件路径：`TRAIN_PATH`、`TEST_PATH`、`SAMPLE_SUBMIT_PATH`。
- [ ] 在 `src/config.py` 中提供 `ensure_directories()`，只创建项目内产物目录，不修改原始数据。
- [ ] 运行配置导入检查：`python -c "from src import config; print(config.TARGET_COL, config.RANDOM_SEED)"`。
- [ ] 运行目录创建检查：`python -c "from src.config import ensure_directories; ensure_directories()"`。
- [ ] 确认 `data/raw/train.csv`、`data/raw/testA.csv`、`data/raw/sample_submit.csv` 三个路径存在。

## 完成标准

- [ ] 其他模块可以通过 `from src.config import ...` 导入配置。
- [ ] 所有配置路径都指向项目内部。
- [ ] 原始数据文件未被修改、重命名或移动。

