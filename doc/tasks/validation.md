# 验证切分模块任务

## 模块目标

提供统一的分层 K 折和时间切分验证索引，所有实验共用同一套 AUC 计算与切分元信息。

## 输入

- `FeatureBundle`
- 原始训练集中的 `issueDate`
- `src/config.py`

## 输出

- `src/validation.py`
- 分层 K 折索引
- 时间切分索引
- 验证策略元信息

## 最小任务

- [ ] 创建 `src/validation.py`。
- [ ] 定义 `make_stratified_folds(y, n_splits=5, random_seed=2026)`。
- [ ] 使用 `StratifiedKFold`，启用 shuffle 和固定随机种子。
- [ ] 输出每折的 `train_idx`、`valid_idx` 和折编号。
- [ ] 定义 `make_time_split(issue_date, valid_ratio=0.2)`。
- [ ] 在时间切分中按 `issueDate` 排序，将时间靠后的样本作为验证集。
- [ ] 定义 `calc_auc(y_true, y_pred)`，统一调用 `roc_auc_score`。
- [ ] 增加检查函数：每折训练索引和验证索引不重叠。
- [ ] 增加检查函数：K 折中每个样本恰好验证一次。
- [ ] 增加检查函数：每折标签比例接近整体标签比例。
- [ ] 增加检查函数：时间切分训练集时间不晚于验证集时间。
- [ ] 运行验证切分检查：从 `load_raw_data()` 和 `build_features()` 获取输入后生成两类切分。

## 完成标准

- [ ] K 折验证可复现。
- [ ] 时间切分可用于关键方案复核。
- [ ] 模型模块只消费索引，不需要自己实现切分逻辑。

