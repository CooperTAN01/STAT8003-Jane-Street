# 数据

各成员通过 [Kaggle 比赛页](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/data) 按规则取得 train.parquet，解压至仓库根目录 raw_data/train.parquet/partition_id=6/part-0.parquet 等路径。ARIMA 入口读取分区 6–9。也可以传入已包含 raw_data 的父目录。不要上传原始数据。
