# 数据读取模块任务

## 模块目标

从官方原始 CSV 中读取训练集、测试集和提交样例，返回稳定的 `RawDataBundle`，并在文件缺失、空文件、列名异常时给出明确错误。

## 输入

- `data/raw/train.csv`
- `data/raw/testA.csv`
- `data/raw/sample_submit.csv`
- `src/config.py`

## 输出

- `src/data_io.py`
- `RawDataBundle`：包含 `train`、`test`、`sample_submit` 三个 `DataFrame`

## 最小任务

- [ ] 创建 `src/data_io.py`。
- [ ] 定义 `read_csv_checked(path)`，读取 CSV 前检查路径存在，读取后检查 DataFrame 非空。
- [ ] 定义 `load_raw_data()`，读取 `TRAIN_PATH`、`TEST_PATH`、`SAMPLE_SUBMIT_PATH`。
- [ ] 在 `load_raw_data()` 中保留原始字段名和原始行顺序，不做清洗、编码或抽样。
- [ ] 在 `load_raw_data()` 中检查训练集包含 `isDefault`。
- [ ] 在 `load_raw_data()` 中检查测试集不包含 `isDefault`。
- [ ] 在 `load_raw_data()` 中检查提交样例列名严格等于 `id,isDefault`。
- [ ] 返回字典结构：`{"train": train, "test": test, "sample_submit": sample_submit}`。
- [ ] 为 `src/data_io.py` 增加命令行自检入口，运行时打印三份数据的行数和列数。
- [ ] 运行读取检查：`python src/data_io.py`。
- [ ] 确认读取流程没有向 `data/raw/` 写入任何文件。

## 完成标准

- [ ] 单独运行 `python src/data_io.py` 能成功读取三份官方文件。
- [ ] 训练集、测试集、提交样例的基本结构被显式校验。
- [ ] 后续模块可直接消费 `load_raw_data()` 返回结果。

