# EDA 第一版发现

## 数据规模与标签

- 训练集：800000 行，47 列。
- 测试集 A：200000 行，46 列。
- 标签 `isDefault` 分布：0 类 640390 条，1 类 159610 条。
- 违约率：0.199513，属于中等不平衡二分类问题，AUC 适合作为主指标。

## 缺失模式

缺失最高字段集中在匿名特征和就业年限：

| 字段 | 训练集缺失率 |
| --- | --- |
| `n11` | 0.087190 |
| `employmentLength` | 0.058499 |
| `n8` | 0.050339 |
| `n0/n1/n2/n3/n5/n6/n7/n9/n12/n13/n14` | 约 0.050338 |
| `n4/n10` | 0.041549 |

测试集缺失模式与训练集接近，说明 baseline 可以先采用统一的无标签缺失填充和缺失统计特征。

## 日期与时间风险

- `issueDate` 范围：2007-06-01 到 2018-12-01。
- `earliesCreditLine` 范围：1944-01-01 到 2015-10-01。
- 两个日期字段均可解析，无非法日期。
- 时间跨度长，必须保留时间切分作为关键方案复核；分层 K 折提升但时间切分下降时不应直接接受。

## 训练测试差异

训练测试的主要均值差异来自 `id`、`employmentTitle`、`annualIncome`、`revolBal`、`title`、`loanAmnt`。其中 `id` 不进入默认建模特征；`employmentTitle`、`title`、`postCode` 属于高基数字段，应优先用稳定编码或频次编码，不做目标编码 baseline。

## Baseline 特征建议

- 默认排除 `id` 和 `isDefault`。
- 数值列统一转数值并用中位数填充。
- 类别列先用稳定 factorize 编码，避免复杂目标编码带来的泄漏。
- 从 `issueDate`、`earliesCreditLine` 派生年份、月份和相对时间。
- 保留匿名特征原值，并加入行级缺失数量。
- 后续可按组测试：日期增强、就业年限规范化、等级有序编码、类别频次、缺失指示、信用区间组合、匿名统计。

## 产物

- `outputs/figures/target_distribution.png`
- `outputs/figures/top_missing_rates_train.png`
