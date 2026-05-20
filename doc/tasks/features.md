# 特征处理模块任务

## 模块目标

将原始训练集和测试集转换为模型可用的特征矩阵，保证训练测试列一致，并支持 baseline 特征组和后续增强特征组开关。

## 输入

- `RawDataBundle`
- `src/config.py`
- EDA 结论

## 输出

- `src/features.py`
- `FeatureBundle`：包含 `X_train`、`y_train`、`X_test`、`feature_names`

## 最小任务

- [ ] 创建 `src/features.py`。
- [ ] 定义 `build_features(raw_data, feature_groups=None)`，默认构建 baseline 特征。
- [ ] 从训练集中剥离 `isDefault` 为 `y_train`。
- [ ] 默认排除 `id`，只保留在输出外部用于追踪和提交。
- [ ] 合并训练集和测试集做无标签相关的统一预处理，处理完成后再按原始行数切回。
- [ ] 实现数值列基础处理：缺失值填充，保留 LightGBM 可接受的数值类型。
- [ ] 实现类别列基础处理：稳定编码，保证训练集和测试集同一类别映射。
- [ ] 实现日期列基础处理：从 `issueDate`、`earliesCreditLine` 派生年份、月份和时间间隔特征。
- [ ] 实现匿名特征基础处理：保留 `n0` 到 `n14` 原值，并增加行级缺失数量。
- [ ] 输出 `feature_names`，保证与 `X_train`、`X_test` 列顺序一致。
- [ ] 增加最小自检：小样本训练和测试 DataFrame 输入后，`X_train.columns` 与 `X_test.columns` 完全一致。
- [ ] 增加最小自检：`X_train` 不包含 `id` 和 `isDefault`。
- [ ] 运行特征构建检查：`python -c "from src.data_io import load_raw_data; from src.features import build_features; fb=build_features(load_raw_data()); print(fb['X_train'].shape, fb['X_test'].shape)"`。

## 完成标准

- [ ] baseline 特征矩阵可以被 LightGBM 直接消费。
- [ ] 训练集和测试集特征列完全一致。
- [ ] 不引入标签泄漏列。

