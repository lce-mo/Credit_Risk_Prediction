# 调参与融合记录

## 当前状态

本轮完成了 LightGBM 参数字典传入、多 seed/多参数预测平均所需的最小融合函数和测试，但未执行完整调参矩阵。当前可追溯的正式实验仍是 baseline。

## 当前对照组

| 实验编号 | 模型 | 特征集 | 验证 | AUC |
| --- | --- | --- | --- | --- |
| `baseline_full_20260519_1105` | LightGBM | baseline | 分层 5 折 | 0.732524 |
| `baseline_full_20260519_1105` | LightGBM | baseline | 时间切分 | 0.719456 |

## 已实现能力

- `src/model_lgbm.py` 支持传入完整 LightGBM 参数字典。
- `src/fusion.py` 支持多份预测按 `id` 顺序校验后平均。
- 融合输入会校验列名、概率范围和 `id` 顺序。

## 下一步调参顺序

1. 降低学习率并增加树数，对比 `learning_rate` 与 `n_estimators`。
2. 调整 `num_leaves`、`max_depth`、`min_child_samples` 控制复杂度。
3. 调整 `subsample`、`colsample_bytree`、`reg_alpha`、`reg_lambda`。
4. 对稳定参数做多 seed 平均。
5. 只在本地验证稳定后生成新的提交文件并写入实验日志。
