# 阶段复盘

## 当前结论

本轮完成了可复现 baseline 工程闭环：数据读取、数据检查、EDA 统计、特征构建、验证切分、LightGBM 训练、提交生成、实验记录和单元测试。完整官方数据 baseline 已生成可提交文件。

## 数据理解

- 训练集 800000 行，测试集 A 200000 行。
- 标签违约率 0.199513，正负样本存在不平衡，但 AUC 仍是合适指标。
- 缺失主要集中在 `n11`、`employmentLength` 和匿名特征组。
- `issueDate` 覆盖 2007-06 到 2018-12，时间跨度较长，必须保留时间切分复核。

## Baseline 方案

- 特征集：`baseline`。
- 模型：LightGBM 二分类。
- 主要参数：`n_estimators=200`、`learning_rate=0.05`、`num_leaves=31`、`min_child_samples=40`、`subsample=0.8`、`colsample_bytree=0.8`、`early_stopping_rounds=30`。
- 分层 5 折 AUC：0.732524。
- 分层 5 折标准差：0.001217。
- 时间切分 AUC：0.719456。
- 实验编号：`baseline_full_20260519_1105`。
- 提交文件：`outputs/submissions/submission_baseline_full_20260519_1105.csv`。
- 最新提交副本：`outputs/submissions/submission.csv`。

## 有效内容

- 基础数值、类别、日期和匿名特征可以支撑第一版稳定 baseline。
- 时间切分 AUC 低于随机分层 K 折，说明时间泛化是后续优化必须关注的风险。
- 提交校验、实验日志和测试已经形成闭环，后续实验可以追溯。

## 未验证内容

- 特征组代码已实现并有单元测试，但未执行完整官方数据分组实验。
- 调参和融合只完成工具函数与记录模板，未执行完整参数矩阵。
- 当前不声明任何特征工程或融合方案带来 AUC 提升。

## 泄漏风险

- 当前特征处理使用 train/test 合并后的无标签统一预处理，符合竞赛 baseline 迭代习惯，但不等同于生产式严格时序验证。
- 未使用目标编码，避免了直接标签泄漏。
- 后续若加入目标统计类特征，必须在每个训练折内 fit，再应用到验证折和测试集。

## 下一步

1. 按 `experiments/notes/feature_iteration.md` 逐组跑完整特征实验。
2. 以时间切分 AUC 作为保守复核指标，筛掉时间不稳定特征。
3. 固定稳定特征集后再做 LightGBM 参数矩阵。
4. 只对通过验证的参数组生成提交并写入实验日志。
