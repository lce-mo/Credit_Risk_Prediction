# 调参与融合模块任务

## 模块目标

在稳定特征集上优化 LightGBM 参数，并在后期比较多 seed、多参数平均以及可选模型融合，所有提升必须有实验记录和可追溯提交文件。

## 输入

- 稳定特征集
- 验证切分
- baseline 对照实验
- OOF 预测与测试集预测
- `src/model_lgbm.py`
- `src/experiment.py`
- `src/predict.py`

## 输出

- 参数实验记录
- 融合实验记录
- 可追溯提交文件
- `experiments/notes/tuning_fusion.md`

## 最小任务

- [ ] 固定当前稳定特征集，记录为调参基线。
- [ ] 在 `src/model_lgbm.py` 中支持传入完整参数字典，不在训练函数内部散落参数。
- [ ] 设计第一批 LightGBM 参数组合：学习率、叶子数、树深、采样参数、正则化参数、早停轮数。
- [ ] 每个参数组合独立运行 K 折训练。
- [ ] 每个参数组合写入 `experiments/experiment_log.csv`。
- [ ] 记录参数组合相对 baseline 的 AUC 变化和标准差变化。
- [ ] 对通过验证的参数组合生成提交文件。
- [ ] 实现多 seed 平均：同一参数、不同随机种子训练后平均测试集预测。
- [ ] 实现多参数平均：多个 LightGBM 参数组合的预测平均。
- [ ] 融合前校验所有预测文件行数一致、`id` 顺序一致。
- [ ] 融合后校验概率仍在 `[0, 1]`。
- [ ] 可选比较 CatBoost 或 XGBoost，只有 baseline 和 LightGBM 调参稳定后再执行。
- [ ] 创建 `experiments/notes/tuning_fusion.md`，记录哪些调参或融合方案有效、无效或待复核。

## 完成标准

- [ ] 参数实验不覆盖 baseline 对照结果。
- [ ] 单模型和融合模型都有 AUC 对比。
- [ ] 关键提交文件能追溯到对应实验记录。

