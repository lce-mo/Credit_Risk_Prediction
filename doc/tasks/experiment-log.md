# 实验记录模块任务

## 模块目标

记录每次关键实验的配置、验证结果、产物路径和结论，保证提交文件可以追溯到特征、模型、参数和 AUC。

## 输入

- 实验编号
- 阶段名称
- 特征组名称
- 模型名称与参数
- 验证策略与 AUC
- 产物路径
- 人工结论

## 输出

- `src/experiment.py`
- `experiments/experiment_log.csv`
- `experiments/notes/*.md`

## 最小任务

- [ ] 创建 `src/experiment.py`。
- [ ] 定义实验记录字段：`experiment_id`、`created_at`、`stage`、`feature_set`、`model`、`params`、`validation`、`cv_auc_mean`、`cv_auc_std`、`time_split_auc`、`submission_path`、`conclusion`。
- [ ] 定义 `create_experiment_id(stage)`，生成可读且唯一的实验编号。
- [ ] 定义 `validate_experiment_record(record)`，缺少必填字段时拒绝写入。
- [ ] 定义 `append_experiment_record(record, log_path)`，追加写入 `experiments/experiment_log.csv`。
- [ ] 写入前检查同一个 `submission_path` 不重复绑定多个实验。
- [ ] 定义 `write_experiment_note(record, note_text)`，将阶段说明写入 `experiments/notes/`。
- [ ] 在 baseline 训练流程中写入第一条实验记录。
- [ ] 运行实验记录自检：构造一条最小记录并追加写入。
- [ ] 人工检查 `experiments/experiment_log.csv` 表头和记录内容。

## 完成标准

- [ ] 每次关键训练或提交都有记录。
- [ ] 提交文件路径能查到唯一实验记录。
- [ ] 记录字段足够解释本地 AUC、特征、参数和结论。

