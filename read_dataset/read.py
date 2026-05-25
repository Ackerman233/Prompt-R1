from datasets import load_dataset

# 直接加载整个本地文件夹或指定文件
dataset = load_dataset("parquet", data_files={"train": "/opt/data/private/src/Prompt-R1/dataset/train_data/train.parquet"})

# 打印出来看看结构
print(dataset["train"][0]) # 打印第一条数据，会自动呈现为标准的 Python 字典（JSON）格式

