# STAT8003 · Jane Street 日内预测

研究 39 个资产的 responder_6。我们关心两个问题：历史目标能预测多远？加入当时可见的市场特征后，LSTM 能否进一步改善预测？

[ARIMA 总结](ARIMA/总体分析报告.md) · [实验过程](ARIMA/实验过程报告.md) · [39 个资产](ARIMA/results/final/39资产中文结果.csv) · [LSTM 接入](LSTM/README.md) · [统一实验设计](docs/experiment_design.md)

## ARIMA 共同测试期结果

169 个日期，6,274,576 条记录。两种场景分别比较。

| 信息条件 | 方法 | 官方 R² | MAE | RMSE |
|---|---|---:|---:|---:|
| 次日公布 | 零预测 | 0 | 0.534063 | 0.814151 |
| 次日公布 | ARIMA 调整版 | −0.001092 | 0.534170 | 0.814574 |
| 即时反馈假设 | 上一时点真值 | 0.804847 | 0.241589 | 0.358642 |
| 即时反馈假设 | ARIMA | 0.837915 | 0.218479 | 0.326800 |

次日公布时，ARIMA 整体未超过零预测。即时反馈时，39 个资产均超过上一时点基线。即时反馈成绩不能当作竞赛成绩。

![ARIMA 对照](ARIMA/figures/final_comparison.png)

## 组员从这里开始

1. 只看成果可直接打开上面的报告。[复现实验](ARIMA/README.md)需要另行[准备数据](data/README.md)。
2. 从最新 main 创建个人分支，例如 git switch -c lstm/baseline。模型代码和汇总结果放在对应目录，通过 Pull Request 合并。
3. 按[预测格式](predictions/README.md)在本地保留逐行输出，用 [evaluation.py](comparison/evaluation.py) 评分。组合方案见 [Hybrid](Hybrid/README.md)。

私有课程项目。请勿提交数据分片、密钥、训练缓存、模型权重或逐行预测。
