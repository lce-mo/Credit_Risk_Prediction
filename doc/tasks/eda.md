# EDA 模块任务

## 模块目标

完成第一版字段理解和探索分析，输出可复用统计函数、EDA notebook 或报告、关键图表和第一版特征处理建议。

## 输入

- `RawDataBundle`
- `experiments/notes/data_check_summary.md`
- `src/data_io.py`
- `src/data_check.py`

## 输出

- `src/eda.py`
- `notebooks/01_eda.ipynb`
- `outputs/figures/`
- `experiments/notes/eda_findings.md`

## 最小任务

- [ ] 创建 `src/eda.py`。
- [ ] 定义 `target_distribution(train)`，输出 `isDefault` 正负样本数量和比例。
- [ ] 定义 `missing_pattern_summary(df)`，输出全局缺失率、列缺失率和匿名特征缺失组合。
- [ ] 定义 `numeric_feature_summary(df)`，输出数值列分位数、极值、均值、标准差和偏态候选。
- [ ] 定义 `categorical_feature_summary(df)`，输出类别列基数、Top 类别和稀有类别比例。
- [ ] 定义 `date_feature_summary(df)`，解析 `issueDate` 和 `earliesCreditLine`，输出日期范围和样本量时间分布。
- [ ] 定义 `train_test_diff_summary(train, test)`，比较关键字段的训练测试分布差异。
- [ ] 创建 `notebooks/01_eda.ipynb`，导入 `src/eda.py` 中的函数，不在 notebook 中复制大量业务逻辑。
- [ ] 在 notebook 中完成标签分布、缺失模式、数值特征、类别特征、日期特征、信用特征和训练测试差异分析。
- [ ] 将关键图表保存到 `outputs/figures/`。
- [ ] 创建 `experiments/notes/eda_findings.md`，记录至少一版特征处理建议和风险点。
- [ ] 运行 notebook 或等价脚本，确认 EDA 函数可以在原始数据上完成。

## 完成标准

- [ ] EDA 结论能解释 baseline 特征处理选择。
- [ ] 关键图表或统计表有文件产物。
- [ ] `src/eda.py` 中的统计函数可脱离 notebook 单独运行。

