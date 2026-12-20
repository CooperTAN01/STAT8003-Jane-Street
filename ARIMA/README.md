# ARIMA_plus 快照

先看[总体报告](总体分析报告.md)和[分资产成绩](results/final/39资产中文结果.csv)。本目录保存最新版代码、参数、图表及汇总结果。reference 中的三个旧版文件仅用于生成前后对比。审计记录对应原始运行。

## 在仓库根目录执行

建议使用 Python 3.11 的独立虚拟环境。

~~~sh
python -m pip install -r requirements.txt
python ARIMA/src/check_protocol.py
python ARIMA/run.py --reports-only
~~~

以上检查和报告生成不需要原始数据。准备好[数据](../data/README.md)后可执行完整实验。

~~~sh
python ARIMA/run.py --workers 4
~~~

如果数据位于别处，追加 --root "包含 raw_data 的目录"。每次都在 ARIMA/runs/ 下新建目录，依次筛选窗口、滚动选阶、冻结参数、做诊断、测试、审计、生成报告。完整重跑耗时较长，不复用旧版缓存，数值优化结果可能有微小差异。

原始报告提及的逐点预测、十步真值表、provenance 历史备份仅保留在原实验目录。代码已包含区间修复。
