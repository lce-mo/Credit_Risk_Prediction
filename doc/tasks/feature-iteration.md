# 特征工程迭代模块任务

## 模块目标

在 baseline 稳定后，按特征组逐步加入新特征，并用分层 K 折和时间切分比较效果，保留有效特征，淘汰无效或不稳定特征。

## 输入

- baseline 特征输出
- EDA 结论
- `src/features.py`
- `src/validation.py`
- `src/model_lgbm.py`
- `src/experiment.py`

## 输出

- 可开关的特征组
- `experiments/notes/feature_iteration.md`
- 特征实验记录
- 有效特征清单

## 最小任务

- [ ] 在 `src/features.py` 中引入 `feature_groups` 配置，默认只启用 `baseline`。
- [ ] 增加特征组 `date_features`：基于 `issueDate`、`earliesCreditLine` 构造时间衍生特征。
- [ ] 增加特征组 `employment_features`：规范化 `employmentLength`。
- [ ] 增加特征组 `grade_features`：处理 `grade` 和 `subGrade` 的有序编码或稳定编码。
- [ ] 增加特征组 `frequency_features`：对高基数类别做频次编码。
- [ ] 增加特征组 `missing_indicator_features`：为关键字段增加缺失指示。
- [ ] 增加特征组 `credit_range_features`：组合 `ficoRangeLow`、`ficoRangeHigh`、`dti` 和逾期相关字段。
- [ ] 增加特征组 `anonymous_stat_features`：对 `n0` 到 `n14` 生成缺失模式和行级统计。
- [ ] 每新增一个特征组，先只打开该组加 baseline 运行一次实验。
- [ ] 每次实验记录分层 K 折均值、标准差和时间切分 AUC。
- [ ] 分层 K 折提升但时间切分下降时，在实验记录中标记泄漏或不稳定风险。
- [ ] 创建 `experiments/notes/feature_iteration.md`，记录每个特征组的结论：保留、淘汰或待复核。
- [ ] 汇总当前默认特征集，写入 `experiments/notes/selected_features.md`。

## 完成标准

- [ ] 每个特征组可以单独开关。
- [ ] 每组特征都有实验记录和结论。
- [ ] 默认特征集只包含有效或已接受风险的特征。

