# 本地逐行文件

每个模型和信息场景单独存放，例如 predictions/LSTM/delayed/。Parquet 字段为 date_id、time_id、symbol_id、weight、y_true、y_pred。前三列联合唯一。

ARIMA 原生文件保存在运行目录 results/final/predictions/symbol_XX/block_DATE.parquet。actual 对应 y_true，P_Delayed_Adjusted 或 P_Immediate_Selected 对应 y_pred。文件已被 Git 忽略。

在仓库根目录运行 python comparison/evaluation.py "predictions/LSTM/delayed/**/*.parquet"。ARIMA 原生文件追加 --arima delayed 或 --arima immediate。执行前安装根目录 requirements.txt。
