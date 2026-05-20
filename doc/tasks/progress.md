# 任务总体进度

更新时间：2026-05-19

## 模块完成状态

- [x] 环境与配置模块：`doc/tasks/env-config.md`
- [x] 数据读取模块：`doc/tasks/data-io.md`
- [x] 数据检查模块：`doc/tasks/data-check.md`
- [x] EDA 模块：`doc/tasks/eda.md`
- [x] 特征处理模块：`doc/tasks/features.md`
- [x] 验证切分模块：`doc/tasks/validation.md`
- [x] LightGBM Baseline 模块：`doc/tasks/lgbm-baseline.md`
- [x] 预测与提交模块：`doc/tasks/submission.md`
- [x] 实验记录模块：`doc/tasks/experiment-log.md`
- [ ] 特征工程迭代模块：`doc/tasks/feature-iteration.md`，代码开关和测试已完成，完整分组实验待执行。
- [ ] 调参与融合模块：`doc/tasks/tuning-fusion.md`，融合工具和测试已完成，完整调参矩阵待执行。
- [x] 总结复盘模块：`doc/tasks/summary-review.md`

## 推荐执行顺序

- [x] 1. 完成环境与配置模块。
- [x] 2. 完成数据读取模块。
- [x] 3. 完成数据检查模块。
- [x] 4. 完成 EDA 模块。
- [x] 5. 完成特征处理模块的 baseline 特征。
- [x] 6. 完成验证切分模块。
- [x] 7. 完成预测与提交模块。
- [x] 8. 完成实验记录模块。
- [x] 9. 完成 LightGBM Baseline 模块。
- [ ] 10. 完成特征工程迭代模块的完整实验。
- [ ] 11. 完成调参与融合模块的完整实验。
- [x] 12. 完成总结复盘模块。

## 阶段验收状态

- [x] 阶段 1：环境与数据检查完成，能读取官方数据并生成检查记录。
- [x] 阶段 2：EDA 完成，输出字段理解和第一版特征建议。
- [x] 阶段 3：Baseline 完成，能生成合法提交文件并记录本地 AUC。
- [ ] 阶段 4：特征工程完成，每组特征有实验记录和取舍结论。
- [ ] 阶段 5：调参与融合完成，关键提交文件可追溯。
- [x] 阶段 6：总结沉淀完成，输出最终复盘和可复用清单。

## 当前 baseline

- 实验编号：`baseline_full_20260519_1105`
- 分层 5 折 AUC：0.732524
- 时间切分 AUC：0.719456
- 提交文件：`outputs/submissions/submission_baseline_full_20260519_1105.csv`
