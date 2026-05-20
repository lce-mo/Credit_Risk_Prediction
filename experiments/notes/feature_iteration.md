# 特征工程迭代记录

## 当前状态

本轮完成了 `src/features.py` 中的特征组开关和单元测试，但未对每个特征组执行完整官方数据的分组实验。因此本文件只记录实现状态和下一步实验顺序，不把任何未验证特征写成有效提升。

## 已实现特征组

| 特征组 | 状态 | 说明 |
| --- | --- | --- |
| `date_features` | 已实现 | 增加季度和信用历史月份数 |
| `employment_features` | 已实现 | 将 `employmentLength` 解析为年数 |
| `grade_features` | 已实现 | `grade`、`subGrade` 有序编码 |
| `frequency_features` | 已实现 | 对类别和高基数字段做无标签频次编码 |
| `missing_indicator_features` | 已实现 | 对存在缺失的字段增加缺失指示 |
| `credit_range_features` | 已实现 | 构造 FICO 均值、区间宽度和信用事件计数 |
| `anonymous_stat_features` | 已实现 | 构造匿名特征缺失数、均值、标准差、极值 |

## 验证规则

- 每次只在 baseline 基础上打开一个特征组。
- 记录分层 5 折 AUC 均值、标准差和时间切分 AUC。
- 分层 K 折提升但时间切分下降时，标记为不稳定，不进入默认特征集。
- 涉及频次或统计的特征属于无标签全量预处理；AUC 可用于竞赛迭代比较，但不等同于生产式严格时序验证。

## 下一步顺序

1. `date_features`
2. `employment_features`
3. `grade_features`
4. `missing_indicator_features`
5. `credit_range_features`
6. `anonymous_stat_features`
7. `frequency_features`
