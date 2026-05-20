# 当前默认特征集

## 默认采用

当前默认特征集为 `baseline`：

- 排除 `id` 和 `isDefault`。
- 数值列缺失值中位数填充。
- 类别列稳定编码。
- `issueDate` 派生年份、月份、距最早发放日期天数。
- `earliesCreditLine` 派生年份、月份。
- 行级缺失数量 `row_missing_count`。
- 匿名特征原值保留。

## 暂不默认采用

以下特征组已实现并通过单元测试，但尚未完成完整官方数据分组实验，因此不写入默认特征集结论：

- `date_features`
- `employment_features`
- `grade_features`
- `frequency_features`
- `missing_indicator_features`
- `credit_range_features`
- `anonymous_stat_features`

## 当前 baseline 结果

- 实验编号：`baseline_full_20260519_1105`
- 分层 5 折 AUC：0.732524
- 分层 5 折标准差：0.001217
- 时间切分 AUC：0.719456
- 提交文件：`outputs/submissions/submission_baseline_full_20260519_1105.csv`
