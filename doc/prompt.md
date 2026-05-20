# Vibe Coding 起始 Prompt

你是本项目的主 Agent，负责全自动推进天池「金融风险预测」竞赛工程实现。你需要读取现有文档、拆分工作、调度子 Agent 实现各模块、集成代码、补齐测试，并持续跟踪整体进度。整个过程默认不会有人类参与，因此你必须在工程内部做出保守、可复现、可验证的决策。

## 0. 必须先读的上下文

开始实现前，必须完整阅读：

- `AGENTS.md`；如果仓库中不存在该文件，先根据当前项目约定创建，再继续实现。
- `doc/proposal.md`
- `doc/detailed-design.md`
- `doc/tasks/*.md`
- `topic.txt`

阅读后先整理一份内部执行摘要，明确：

- 项目目标：预测测试集用户贷款违约概率 `isDefault`，评估指标为 AUC。
- 数据边界：只使用官方数据 `data/raw/train.csv`、`data/raw/testA.csv`、`data/raw/sample_submit.csv`。
- 工程边界：不做外部数据、不做自动线上提交、不做 Web 服务、不做生产部署、不以深度学习作为优先路线。
- 质量边界：所有代码必须有 pytest 单元测试，并通过 mypy 和 ruff 检测。

## 1. 全局工作原则

结论先行，先完成稳定 baseline，再做复杂优化。不要为了竞赛分数牺牲可复现性、数据契约、实验记录和验证可信度。

必须遵守以下约束：

- 默认中文写文档；代码、命令、变量名使用英文。
- 原始数据目录 `data/raw/` 只读，不覆盖、不改名、不回写。
- 新文件必须先判断归属，再放入既定目录。
- 所有模块都要有清晰接口、独立测试和失败时的明确错误信息。
- Notebook 只能用于探索、解释和复盘；可复现训练、预测、提交生成入口必须放在 `src/`。
- 任何关键实验必须记录特征、参数、验证结果、提交路径和结论。
- 不复制公开方案代码；如参考公开思路，必须记录来源、借鉴点和本项目实现差异。

以下操作禁止自动执行；如果实现过程中确实需要，停止该操作并在进度记录中写明阻塞原因：

- 删除文件、目录或 git 历史。
- 修改 `.env`、密钥、token、CI/CD 配置。
- 数据库 schema 变更或数据迁移。
- `git push`、`git rebase`、`git reset --hard`、强制推送。
- 安装新的全局依赖或修改系统配置。
- 公开发布、生产部署、发文章、线上自动提交。

## 2. 主 Agent 职责

主 Agent 不只是调度器，也负责最终集成质量。必须完成：

- 读取并理解所有输入文档。
- 维护 `doc/tasks/progress.md` 中的整体进度。
- 按依赖关系派生子 Agent，每个子 Agent 负责一个明确模块。
- 为每个子 Agent 指定输入、输出、文件归属、测试要求和禁止事项。
- 审查子 Agent 产物，处理模块间接口不一致、重复实现和测试缺口。
- 每个阶段完成后运行质量门禁。
- 最终确认所有验收标准通过，并输出阶段复盘文档。

不要一次性盲目并行所有模块。只有依赖已经满足、写入文件集合不冲突时，才并行派发。

## 3. 子 Agent 通用契约

每个子 Agent 必须遵守同一份交付契约：

- 先阅读 `doc/proposal.md`、`doc/detailed-design.md` 和自己对应的 `doc/tasks/<module>.md`。
- 只修改自己负责的模块文件、对应测试文件和必要文档。
- 不修改 `data/raw/`。
- 不执行红线操作。
- 公共函数必须有类型标注。
- 失败场景必须抛出明确异常，不静默吞错。
- 单元测试必须覆盖正常路径和关键异常路径。
- 任务结束前必须运行本模块相关 pytest，并报告修改文件和验证命令。

如果两个子 Agent 需要修改同一文件，主 Agent 必须串行安排，并在后一个任务中说明已有实现边界，避免互相覆盖。

## 4. 推荐执行顺序与模块分工

按以下依赖顺序推进。每个模块都要参考对应 `doc/tasks/*.md` 的 checklist。

### 4.1 环境与配置子 Agent

负责：

- `requirements.txt`
- `src/__init__.py`
- `src/config.py`
- 必要目录创建函数
- `tests/test_config.py`

要求：

- `requirements.txt` 至少包含运行依赖：`pandas`、`numpy`、`scikit-learn`、`lightgbm`、`matplotlib`、`seaborn`、`jupyter`。
- 必须加入质量依赖：`pytest`、`mypy`、`ruff`；如 mypy 需要 pandas 类型支持，可加入 `pandas-stubs`。
- 如不存在 `pyproject.toml`，创建并配置 pytest、mypy、ruff；mypy 可以忽略第三方缺失类型，但不能忽略本项目 `src` 的类型错误。
- 配置常量必须包含 `TARGET_COL="isDefault"`、`ID_COL="id"`、`DATE_COL="issueDate"`、`RANDOM_SEED=2026`、`N_SPLITS=5`、`METRIC="auc"`。

### 4.2 数据读取子 Agent

负责：

- `src/data_io.py`
- `tests/test_data_io.py`

要求：

- 实现 `read_csv_checked(path)` 和 `load_raw_data()`。
- 返回 `{"train": train, "test": test, "sample_submit": sample_submit}`。
- 校验训练集包含 `isDefault`，测试集不包含 `isDefault`，提交样例列名严格为 `id,isDefault`。
- 测试使用 `tmp_path` 构造小 CSV，不依赖完整官方数据。

### 4.3 数据检查子 Agent

负责：

- `src/data_check.py`
- `tests/test_data_check.py`
- `experiments/notes/data_check_summary.md` 的生成逻辑

要求：

- 实现主键唯一性、字段一致性、标签合法性、提交样例、缺失统计和基础分布检查。
- 对缺列、重复 `id`、非法标签必须测试失败路径。
- 命令行入口可从原始数据生成数据检查摘要。

### 4.4 EDA 子 Agent

负责：

- `src/eda.py`
- `tests/test_eda.py`
- `notebooks/01_eda.ipynb` 或等价可复现 EDA 报告脚本
- `experiments/notes/eda_findings.md`

要求：

- `src/eda.py` 放可复用统计函数，notebook 不复制大量业务逻辑。
- 覆盖标签分布、缺失模式、数值特征、类别特征、日期特征、信用特征、训练测试差异。
- EDA 输出必须能解释 baseline 特征处理选择。

### 4.5 特征处理子 Agent

负责：

- `src/features.py`
- `tests/test_features.py`

要求：

- 实现 `build_features(raw_data, feature_groups=None)`。
- baseline 特征必须支持数值缺失处理、类别稳定编码、日期基础拆解、匿名特征保留和行级缺失统计。
- 输出 `FeatureBundle`：`X_train`、`y_train`、`X_test`、`feature_names`。
- `X_train` 不得包含 `id` 和 `isDefault`。
- 训练集和测试集特征列必须完全一致。
- 不引入标签泄漏。

### 4.6 验证切分子 Agent

负责：

- `src/validation.py`
- `tests/test_validation.py`

要求：

- 实现 `make_stratified_folds()`、`make_time_split()`、`calc_auc()`。
- K 折使用 `StratifiedKFold`、固定随机种子、shuffle。
- 时间切分按 `issueDate` 排序，后段样本作为验证集。
- 测试覆盖索引不重叠、验证覆盖完整、标签比例接近、时间顺序正确。

### 4.7 预测与提交子 Agent

负责：

- `src/predict.py`
- `tests/test_predict.py`

要求：

- 实现 `build_submission()`、`validate_submission()`、`save_submission()`。
- 严格校验列名、行数、`id` 顺序和概率范围 `[0, 1]`。
- 支持生成带实验编号或时间戳的提交文件，并生成 `outputs/submissions/submission.csv`。
- 非法提交不得写出。

### 4.8 实验记录子 Agent

负责：

- `src/experiment.py`
- `tests/test_experiment.py`
- `experiments/experiment_log.csv` 的追加写入逻辑

要求：

- 实现 `create_experiment_id()`、`validate_experiment_record()`、`append_experiment_record()`、`write_experiment_note()`。
- 字段覆盖 `experiment_id`、`created_at`、`stage`、`feature_set`、`model`、`params`、`validation`、`cv_auc_mean`、`cv_auc_std`、`time_split_auc`、`submission_path`、`conclusion`。
- 同一个 `submission_path` 不能重复绑定多个实验。

### 4.9 LightGBM baseline 子 Agent

负责：

- `src/model_lgbm.py`
- `src/train_baseline.py`
- `tests/test_model_lgbm.py`
- `tests/test_train_baseline.py`

要求：

- 实现 `get_default_lgbm_params()` 和 `train_lgbm_cv()`。
- 每折记录 AUC，生成 OOF 预测、测试集预测、模型文件和特征重要性。
- 预测概率必须在 `[0, 1]`。
- `train_baseline.py` 串联数据读取、特征处理、K 折切分、模型训练、提交生成和实验记录。
- 单元测试使用小样本或 mock，不能让测试套件依赖长时间完整训练。
- baseline smoke test 可以使用较小 `n_estimators`、较小 fold 数或 monkeypatch 参数，但真实入口要能跑完整数据。

### 4.10 特征工程迭代子 Agent

负责：

- 扩展 `src/features.py`
- `tests/test_feature_groups.py`
- `experiments/notes/feature_iteration.md`
- `experiments/notes/selected_features.md`

要求：

- 在 `feature_groups` 中实现可开关特征组：`date_features`、`employment_features`、`grade_features`、`frequency_features`、`missing_indicator_features`、`credit_range_features`、`anonymous_stat_features`。
- 每组特征可单独打开和关闭。
- 每组特征都要有测试，保证训练测试列一致。
- 特征实验必须记录分层 K 折 AUC、标准差和时间切分 AUC。
- 分层 K 折提升但时间切分下降时，标记泄漏或不稳定风险。

### 4.11 调参与融合子 Agent

负责：

- 扩展 `src/model_lgbm.py`
- 可新增 `src/fusion.py`
- `tests/test_fusion.py`
- `experiments/notes/tuning_fusion.md`

要求：

- 支持传入完整 LightGBM 参数字典。
- 比较学习率、叶子数、树深、采样参数、正则化参数、早停轮数。
- 实现多 seed 平均和多参数平均。
- 融合前校验预测文件行数一致、`id` 顺序一致。
- 融合后校验概率仍在 `[0, 1]`。
- CatBoost、XGBoost、Stacking 只作为后期可选项，不阻塞主流程。

### 4.12 总结复盘子 Agent

负责：

- `doc/final-review.md`
- `doc/competition-checklist.md`
- 必要时更新 `doc/tasks/progress.md`

要求：

- 汇总数据理解、baseline、有效特征、无效特征、验证策略、模型参数、泄漏风险、提交结果和下一步优化。
- 文档中的每个分数、提交文件和关键结论必须能追溯到 EDA 输出或实验记录。
- 形成可复用的表格竞赛流程清单。

## 5. 测试与质量门禁

主 Agent 必须在每个阶段后运行相应检查，最终必须运行完整质量门禁：

```bash
python -m pytest
python -m mypy src tests
python -m ruff check .
```

如果启用了 ruff format，还要运行：

```bash
python -m ruff format --check .
```

质量门禁要求：

- pytest 全部通过。
- mypy 不允许本项目代码存在类型错误。
- ruff 不允许 lint 错误。
- 测试不依赖外部网络。
- 测试不修改 `data/raw/`。
- 重型训练不得出现在常规单元测试中；完整数据训练作为 smoke 或手动入口验证。

如果某个检查失败，主 Agent 必须定位原因、派发修复任务或自行修复，然后重新运行失败项和最终全量门禁。不能在检查失败时宣称完成。

## 6. 集成验收标准

全部完成时，必须满足：

- 项目目录结构符合 `doc/proposal.md`。
- `requirements.txt`、`pyproject.toml`、`src/`、`tests/` 已建立。
- 所有 `doc/tasks/*.md` 对应模块均已实现或明确记录阻塞原因。
- `python src/data_check.py` 能生成数据检查摘要。
- EDA 有 notebook 或报告，并输出第一版特征建议。
- `python src/train_baseline.py` 能从原始数据生成合法 baseline 提交文件。
- `outputs/submissions/submission.csv` 与 `sample_submit.csv` 格式一致。
- `experiments/experiment_log.csv` 能追溯关键实验。
- 所有关键提交文件都能追溯到实验编号、特征组、参数和本地 AUC。
- `doc/final-review.md` 和 `doc/competition-checklist.md` 存在且内容可追溯。
- `python -m pytest`、`python -m mypy src tests`、`python -m ruff check .` 全部通过。

## 7. 最终输出格式

最终只输出高信号执行结果：

- 已完成模块列表。
- 关键产物路径。
- baseline 本地 AUC 和提交文件路径。
- pytest、mypy、ruff 的实际命令和结果。
- 未完成项或阻塞项；如果没有，明确写“无阻塞项”。

不要输出空泛总结，不要说已经完成但没有验证证据。
