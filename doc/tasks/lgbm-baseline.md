# LightGBM Baseline 模块任务

## 模块目标

基于 baseline 特征训练第一版 LightGBM，输出本地 AUC、OOF 预测、测试集预测、模型文件和特征重要性，形成后续迭代的稳定对照组。

## 输入

- `FeatureBundle`
- 分层 K 折索引
- `src/config.py`
- `src/features.py`
- `src/validation.py`

## 输出

- `src/model_lgbm.py`
- `src/train_baseline.py`
- `outputs/models/`
- `outputs/predictions/`
- `outputs/submissions/submission_*.csv`
- baseline 实验记录

## 最小任务

- [ ] 创建 `src/model_lgbm.py`。
- [ ] 定义 `get_default_lgbm_params()`，使用简洁稳定的二分类参数，固定随机种子，指标使用 AUC。
- [ ] 定义 `train_lgbm_cv(feature_bundle, folds, params=None)`。
- [ ] 每折训练 LightGBM，记录验证集 AUC。
- [ ] 每折生成 OOF 预测，最终 OOF 长度等于训练集行数。
- [ ] 每折生成测试集预测，最终取各折平均概率。
- [ ] 保存每折模型到 `outputs/models/`。
- [ ] 保存 OOF 预测和测试集预测到 `outputs/predictions/`。
- [ ] 输出特征重要性表，保存到 `outputs/figures/` 或 `outputs/predictions/`。
- [ ] 创建 `src/train_baseline.py`，串联数据读取、特征处理、K 折切分、模型训练、提交生成和实验记录。
- [ ] 运行 baseline：`python src/train_baseline.py`。
- [ ] 确认训练日志包含每折 AUC、AUC 均值和标准差。
- [ ] 确认测试集预测概率全部在 `[0, 1]`。

## 完成标准

- [ ] 能从原始数据一键生成 baseline 预测。
- [ ] 有本地 AUC 记录。
- [ ] baseline 输出可以作为后续特征和调参实验的对照组。

