# 数据检查模块任务

## 模块目标

对原始数据做结构和质量检查，输出可复盘的数据检查摘要，提前发现字段不一致、重复主键、非法标签和提交样例异常。

## 输入

- `RawDataBundle`
- `src/config.py`
- `src/data_io.py`

## 输出

- `src/data_check.py`
- `experiments/notes/data_check_summary.md`

## 最小任务

- [ ] 创建 `src/data_check.py`。
- [ ] 定义 `check_id_unique(train, test)`，分别检查 `train.id` 和 `test.id` 不重复。
- [ ] 定义 `check_feature_columns(train, test)`，检查训练集去掉 `isDefault` 后与测试集字段集合一致。
- [ ] 定义 `check_target_values(train)`，检查 `isDefault` 只包含 0 和 1。
- [ ] 定义 `check_sample_submit(test, sample_submit)`，检查提交样例列名、行数和 `id` 顺序。
- [ ] 定义 `build_missing_summary(train, test)`，输出每列缺失数量和缺失率。
- [ ] 定义 `build_basic_summary(train, test)`，输出行数、列数、标签比例、数值列范围、类别列基数。
- [ ] 定义 `run_data_checks(raw_data)`，串联所有检查并返回摘要字典。
- [ ] 将检查摘要保存为 `experiments/notes/data_check_summary.md`。
- [ ] 为 `src/data_check.py` 增加命令行入口，调用 `load_raw_data()` 后运行所有检查。
- [ ] 运行检查：`python src/data_check.py`。
- [ ] 人工查看 `experiments/notes/data_check_summary.md`，确认包含行数、列数、字段一致性、标签分布和缺失统计。

## 完成标准

- [ ] 原始数据结构异常时能直接失败并说明原因。
- [ ] 正常数据能生成完整检查摘要。
- [ ] 数据检查结果可被 EDA 和 baseline 阶段引用。

