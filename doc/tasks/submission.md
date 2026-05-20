# 预测与提交模块任务

## 模块目标

将测试集预测概率转换为符合官方格式的提交文件，并在行数、列名、主键顺序和概率范围异常时直接失败。

## 输入

- 测试集 `id`
- 测试集预测概率
- `sample_submit.csv`
- `src/config.py`

## 输出

- `src/predict.py`
- `outputs/submissions/submission_*.csv`

## 最小任务

- [ ] 创建 `src/predict.py`。
- [ ] 定义 `build_submission(test_ids, predictions)`，返回两列 DataFrame：`id`、`isDefault`。
- [ ] 定义 `validate_submission(submission, sample_submit, test_ids)`。
- [ ] 校验提交列名严格等于 `id,isDefault`。
- [ ] 校验提交行数与测试集行数一致。
- [ ] 校验提交 `id` 顺序与测试集一致。
- [ ] 校验 `isDefault` 概率全部在 `[0, 1]`。
- [ ] 定义 `save_submission(submission, output_dir, experiment_id)`，输出带实验编号或时间戳的 CSV。
- [ ] 支持同时生成一份最新提交文件 `outputs/submissions/submission.csv`，便于手动上传。
- [ ] 增加最小自检：使用全 0.5 概率生成合法提交文件。
- [ ] 增加异常自检：概率越界时必须报错。
- [ ] 在 `src/train_baseline.py` 中调用提交模块生成 baseline 提交文件。

## 完成标准

- [ ] 生成文件格式与 `sample_submit.csv` 一致。
- [ ] 非法提交不能静默写出。
- [ ] 任意提交文件能追溯到对应预测概率来源。

