"""Generate concise Chinese discussion reports from completed results."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import load,dump,aggregate,window,STEPS,fit_model

LABELS={'Zero':'始终预测0','TrainingMean':'最近20天训练均值',
    'PreviousDaySameTime':'昨天相同时点','LastPublishedValue':'最后已公布真值',
    'ImmediatePersistence':'即时上一真值','Phase1_ARMA11':'20天ARMA(1,1)对照',
    'Delayed_Selected':'新候选选出的ARIMA（次日标签）','Delayed_Adjusted':'新ARIMA加开发期调整（次日标签）',
    'Immediate_SameModel':'延迟版相同参数改为即时反馈','Immediate_Selected':'新候选选出的ARIMA（即时反馈）'}


def table(headers,rows):
    lines=['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
    for row in rows:lines.append('| '+' | '.join(map(str,row))+' |')
    return '\n'.join(lines)


def reports(folder,root):
    audit=load(folder/'audit_results.json')
    if audit['status']!='passed':raise RuntimeError('Result audit did not pass')
    out=folder/'results'/'final'
    scores=pd.read_csv(out/'aggregate_metrics.csv').set_index('method')
    assets=pd.read_csv(out/'per_asset_metrics.csv')
    selected=pd.read_csv(folder/'results'/'tune'/'selected_models.csv')
    screen=pd.read_csv(folder/'results'/'screen'/'window_trend_comparison.csv')
    dev=pd.read_csv(folder/'results'/'tune'/'selected_aggregate_metrics.csv').set_index('method')
    candidates=pd.read_csv(folder/'results'/'tune'/'candidate_per_asset.csv')
    old=pd.read_csv(root/'ARIMA_phase23'/'results'/'final'/'aggregate_metrics.csv').set_index('method')
    old_assets=pd.read_csv(root/'ARIMA_phase23'/'results'/'final'/'per_asset_metrics.csv')
    protocol=load(folder/'frozen_protocol.json')
    diagnostics=pd.read_csv(folder/'results'/'diagnostics'/'diagnostics.csv')
    extensions=pd.read_csv(folder/'results'/'diagnostics'/'overparameterization.csv')
    fits=pd.read_csv(out/'fits.csv')
    case=load(out/'course_case_explanation.json')
    old_case=load(root/'ARIMA_phase23'/'results'/'final'/'course_case_explanation.json')
    repair=load(folder/'interval_repair_audit.json') if (folder/'interval_repair_audit.json').exists() else None
    repair_note='' if repair is None else f"修复了高阶模型重估日的预测方差保存问题，补齐{repair['fixed_final_rows']:,}条测试记录的区间。所有点预测数组及官方R²、MAE、RMSE逐项相同。原始代码和旧评分快照保存在provenance，修复核对见interval_repair_audit.json，源代码修订记录见source_revision.json。"
    choices=load(folder/'results'/'screen'/'choices.json')
    raw=diagnostics.drop_duplicates(['symbol_id','window','trend'])
    case_sid=19
    qdist=selected.groupby(['regime','window','trend','model']).size().reset_index(name='assets')
    qdist.to_csv(folder/'results'/'tune'/'selected_model_distribution.csv',index=False)
    development_comparison=[]
    for regime in ['delay','immediate']:
        low_rows=[]
        unrestricted_rows=[]
        high_better=0
        for s in selected[selected.regime==regime].itertuples():
            eligible=candidates[(candidates.regime==regime)&(candidates.symbol_id==s.symbol_id)&
                (candidates.window==s.window)&(candidates.trend==s.trend)&(candidates.model!='Mean')]
            low=eligible[~eligible.model.isin(['MA19','MA20','MA25','MA26'])].sort_values('wse').iloc[0]
            new=eligible[eligible.model==s.model].iloc[0]
            low_rows.append(low)
            unrestricted_rows.append(new)
            high_better+=int(new.wse<low.wse)
        low_wse=sum(r.wse for r in low_rows)
        chosen_wse=sum(r.wse for r in unrestricted_rows)
        denominator=sum(r.wy2 for r in low_rows)
        development_comparison.append({'regime':regime,'low_order_best_R2':1-low_wse/denominator,
            'expanded_selected_R2':1-chosen_wse/denominator,
            'weighted_error_reduction':1-chosen_wse/low_wse,
            'assets_selected_better_than_best_low_order':high_better,
            'scope':'same selected window/trend and same 30 development dates; development selection scores'})
    pd.DataFrame(development_comparison).to_csv(folder/'results'/'tune'/'high_order_development_comparison.csv',index=False)

    # Aggregate scores and equal-asset descriptive summaries answer different questions.
    macro=assets.groupby('method').agg(mean_asset_MAE=('MAE','mean'),mean_asset_RMSE=('RMSE','mean'),
        mean_asset_R2=('weighted_R2','mean'),median_asset_R2=('weighted_R2','median'),
        assets_positive_R2=('weighted_R2',lambda x:int((x>0).sum()))).reset_index()
    macro.to_csv(out/'equal_asset_summary.csv',index=False)
    discussion=[]
    for sid in range(39):
        row={'资产':sid}
        for regime,method,baseline in [('delay','Delayed_Adjusted','Zero'),('immediate','Immediate_Selected','ImmediatePersistence')]:
            r=assets[(assets.symbol_id==sid)&(assets.method==method)].iloc[0]
            b=assets[(assets.symbol_id==sid)&(assets.method==baseline)].iloc[0]
            before=old_assets[(old_assets.symbol_id==sid)&(old_assets.method==method)].iloc[0]
            s=selected[(selected.symbol_id==sid)&(selected.regime==regime)].iloc[0]
            prefix='次日标签' if regime=='delay' else '即时反馈'
            row.update({prefix+'模型':s.model,prefix+'窗口天':int(s.window),prefix+'含均值':s.trend=='c',
                prefix+'R方':r.weighted_R2,prefix+'MAE':r.MAE,prefix+'RMSE':r.RMSE,
                prefix+'比旧版R方变化':r.weighted_R2-before.weighted_R2,
                prefix+'相对基线加权误差减少':1-r.wse/b.wse})
        discussion.append(row)
    discussion=pd.DataFrame(discussion)
    discussion.to_csv(out/'39资产中文结果.csv',index=False,encoding='utf-8-sig')
    comparison=[]
    for method in ['Delayed_Selected','Delayed_Adjusted','Immediate_SameModel','Immediate_Selected']:
        r=scores.loc[method];b=old.loc[method]
        comparison.append({'method':method,'old_R2':b.weighted_R2,'new_R2':r.weighted_R2,
            'R2_change':r.weighted_R2-b.weighted_R2,'old_MAE':b.MAE,'new_MAE':r.MAE,
            'old_RMSE':b.RMSE,'new_RMSE':r.RMSE,'weighted_error_reduction_vs_old':1-r.wse/b.wse})
    pd.DataFrame(comparison).to_csv(out/'previous_version_comparison.csv',index=False)
    checks=[]
    for regime,method in [('delay','Delayed_Selected'),('immediate','Immediate_Selected')]:
        high=selected[(selected.regime==regime)&(selected.q>=19)]
        checks.append((regime,len(high)))
    delayed=scores.loc['Delayed_Adjusted'];immediate=scores.loc['Immediate_Selected']
    delayed_positive=int((discussion['次日标签R方']>0).sum())
    immediate_better=int((discussion['即时反馈相对基线加权误差减少']>0).sum())
    reduction=1-immediate.wse/scores.loc['ImmediatePersistence','wse']
    improvement=1-immediate.wse/old.loc['Immediate_Selected','wse']

    def score_table(methods):
        return table(['方法','MAE','RMSE','官方加权R²'],[
            [LABELS[name],f'{scores.loc[name,"MAE"]:.6f}',f'{scores.loc[name,"RMSE"]:.6f}',
             f'{scores.loc[name,"weighted_R2"]:.6f}'] for name in methods])

    decision='超过零预测' if delayed.weighted_R2>0 else '仍未超过零预测'
    improved='改善' if improvement>0 else '增加'
    text=f'''# ARIMA plus 总体结果与会议讨论

本轮把两套已有研究合并，保留39资产的滚动验证，并加入MA(19)、MA(20)、MA(25)、MA(26)。共同测试日期为1530—1698，共{audit['final_rows']:,}条记录。

**次日标签版{decision}，官方R²={delayed.weighted_R2:.6f}。即时反馈版R²={immediate.weighted_R2:.6f}，相对上一真值基线减少{reduction:.2%}的加权平方误差。**

## 1 先看共同测试成绩

### Kaggle次日标签规则

预测今天时，只能使用昨天及更早公布的目标。当前版本只使用历史responder_6。比赛逐时点提供的市场特征可用于其他模型，本轮ARIMA未加入这些特征。

{score_table(['Zero','TrainingMean','LastPublishedValue','Delayed_Selected','Delayed_Adjusted'])}

### 即时反馈假设

预测一个时点后读取该点真值，再预测下一点。

{score_table(['Zero','ImmediatePersistence','Immediate_SameModel','Immediate_Selected'])}

R²衡量相对猜0减少多少加权平方误差。MAE是平均绝对偏差，RMSE更重罚大错误，两者越低越好。即时反馈与次日标签分别回答不同信息条件下的预测问题。

## 2 加入高阶MA后，具体改变了什么

{table(['方案','旧版R²','新版R²','R²变化'],[[LABELS[r['method']],f"{r['old_R2']:.6f}",f"{r['new_R2']:.6f}",f"{r['R2_change']:+.6f}"] for r in comparison])}

即时版相对旧版{'减少' if improvement>=0 else '增加'}{abs(improvement):.2%}的加权平方误差。这次比较同时重新选择窗口、均值设置和阶数，所以总体变化代表整套新方案的效果。开发区同窗口候选表可进一步判断高阶结构本身的作用。

MA(20)表示使用过去20步冲击，单位是观测时点。选定模型分布如下。

{table(['信息规则','窗口天数','均值设置','模型','资产数'],[['次日标签' if r.regime=='delay' else '即时反馈',int(r.window),'估计均值' if r.trend=='c' else '零均值',r.model,int(r.assets)] for r in qdist.itertuples()])}

次日标签版有{checks[0][1]}个资产选到高阶MA，即时版有{checks[1][1]}个。高阶MA能描述较长的短期相关，但没有新标签时，纯MA(q)在超过q步后的点预测会回到模型均值。

在相同窗口、均值设置和30个开发日期上，扩大候选前后的对照如下。该表用于解释选模依据，成绩参与过选择。

{table(['规则','仅低阶候选最佳R²','扩大候选后R²','加权误差减少'],[['次日标签' if r['regime']=='delay' else '即时反馈',f"{r['low_order_best_R2']:.6f}",f"{r['expanded_selected_R2']:.6f}",f"{r['weighted_error_reduction']:.2%}"] for r in development_comparison])}

## 3 效果是否普遍

- 次日标签版有{delayed_positive}/39个资产超过零预测。
- 即时反馈版有{immediate_better}/39个资产超过上一真值基线。
- 整体指标把所有真实评分记录合并后计算。各资产R²的简单平均另见“equal_asset_summary.csv”，其含义是每个资产同等权重。
- 逐资产的模型、窗口、三项指标及与旧版变化，见[39资产中文结果](results/final/39资产中文结果.csv)。

## 4 课程建模步骤得到了什么

| 步骤 | 本轮证据与解释 |
|---|---|
| 平稳性与变换 | {len(raw)}组训练设置中，ADF拒绝单位根{int((raw.adf_pvalue<.05).sum())}组，KPSS拒绝水平平稳{int((raw.kpss_pvalue_reported<.05).sum())}组；采用d=0作为均值模型，并记录局部不稳定 |
| ACF/PACF识别 | 保存代表性训练时间图、ACF/PACF和逐资产相关表，结合低阶与19—26阶MA候选 |
| 参数与替代模型 | 保存训练估计、候选验证和双向扩阶结果；AIC/BIC只在同一训练样本上比较 |
| 残差相关 | 使用K=30/40/60/100，{len(diagnostics)}组诊断中{int(diagnostics.LB_all_pass.sum())}组同时通过四项检查 |
| 正态性与波动 | {int((diagnostics.JB_pvalue<.05).sum())}组残差JB拒绝正态，{int((diagnostics.ARCH10_pvalue<.05).sum())}组ARCH拒绝无波动相关；区间要同时看覆盖和宽度 |
| 固定十步预测 | 预先沿用资产19、日期1698末十点的课程案例，MAE={case['MAE']:.4f}、RMSE={case['RMSE']:.4f}；十步中途不读取答案 |

最终共{len(fits):,}次系数估计，失败{int((fits.status!='ok').sum())}次。所有真实可用记录均纳入评分。

资产19固定十步案例的RMSE为{case['RMSE']:.4f}，旧版为{old_case['RMSE']:.4f}；这个案例中新版误差更大，而上表的整体即时一步预测有所改善。

## 5 报告撰写主线

1. 提出问题——匿名时点目标在两种标签公布条件下，历史ARIMA是否有预测能力。
2. 说明数据——39资产分别排序，保留缺席日期网格；解释已公布标签与当日标签的区别。
3. 展示一个资产的时间图、平稳性和相关图，提出候选，再估计并检查残差。
4. 用开发区滚动验证选择窗口、均值和阶数，解释高阶候选带来的变化。
5. 固定设置后，用共同169日期评价，先与基线比较，再与旧ARIMA及LSTM同规则结果比较。
6. 用逐资产结果和十步案例解释平均成绩，最后根据诊断提出后续改进。

## 6 下一步讨论

- 若Kaggle版仍接近零预测，优先检验当时可见特征的ARIMAX或回归加ARMA误差，补充当天市场信息。
- 若高阶MA改善即时版，保留对多个日期稳定有效的阶数，不为通过单个检验持续加参数。
- 若波动检查仍有问题，可研究GARCH或区间校准，重点评价覆盖率与区间宽度。
- 与LSTM比较时统一测试记录和标签规则，并列出输入特征、训练窗口与重估频率。

本轮是已使用日期上的共同复评。阶数、窗口和调整系数由1530以前的开发数据选择。原始数据与此前实验保留，复用的旧低阶结果清单见reuse_manifest.json。

详细过程见[实验过程报告](实验过程报告.md)，所有逐点预测保存在results/final/predictions。复核结果见audit_results.json。
'''
    (folder/'总体分析报告.md').write_text(text,encoding='utf-8')
    rows=[]
    for r in comparison:rows.append([LABELS[r['method']],('减少' if r['weighted_error_reduction_vs_old']>=0 else '增加')+f"{abs(r['weighted_error_reduction_vs_old']):.3%}"])
    detail=f'''# ARIMA plus 实验过程报告

## 1 共同约定与输入

- 目标为原始时点responder_6，39资产分别建模。
- 开发区截止1529，共同评估1530—1698。
- 主指标官方加权R²，辅助MAE、RMSE。整体评分合并全部记录，逐资产及等权资产汇总另行保存。
- 两套信息条件分别运行。次日标签预测期间不读取当天真实目标，即时反馈只读取此前时点的真实目标。
- 目标缺失日保留968位置的缺失网格，模型跨过该时间段推进状态。

## 2 窗口与均值设置筛选

在1160、1320、1480三个起点，比较10/20/60天训练窗和含/不含均值。每起点验证随后5天，每天接收新公布的前日标签，但5天内系数不重估。

ARMA(1,1)和MA(20)共同参与窗口筛选，取开发加权平方误差最低的模型与窗口设置，再进入逐资产结构选择。

{table(['规则','选定窗口天数','均值','筛选模型','开发R²'],[['次日标签' if regime=='delay' else '即时反馈',spec['window'],spec['trend'],spec.get('screen_model',''),f"{spec['weighted_R2']:.6f}"] for regime,spec in choices.items()])}

## 3 结构选择与滚动原点

六个起点为1160、1200、1320、1360、1480、1500，每轮5天，共30个不同验证日期。筛选阶段的15天已包括在这30天内。

候选包含Mean、AR1、AR2、MA1、ARMA11、ARMA21、ARMA12、MA19、MA20、MA25、MA26。均值和零保留为基线。动态模型至少六次中五次估计成功才可选，距离最低加权平方误差不超过0.05%时优先低阶。

参数估计使用未加权高斯似然，官方权重用于预测评分与选择。高阶采用集中估计创新方差的精确高斯似然，并用Kalman完整网格似然核验。纯MA跨过整日缺席时，两个观测块之间的间隔大于q，它们的边际似然可独立相加。高阶ARMA遇缺失则使用Kalman似然。所有优化状态、参数、警告和耗时已保存。

旧低阶记录在训练样本和规则相同时直接复用。新的内存节省过滤使用末端状态和协方差继续下一日，已核对高阶似然、整日缺失和逐点因果顺序。

## 4 参数、扩阶与模型充分性

在开发截止1529对每个选定模型拟合，并分别增加一阶AR和MA。保存参数标准误、p值、AIC/AICc/BIC、根与收敛。K统一为30、40、60、100，并扣除p+q自由度。

新候选的开发拟合记录也有残差相关检查。旧低阶复用记录保留原始内容。最终选定模型及双向扩阶进行了统一诊断。

原序列检验使用最长连续训练段最后最多5000点，残差检验使用去掉初始30个位置后的最长连续段。原始序列的ADF、KPSS、偏度、峰度与JB结果用于解释平稳性和分布。残差JB、ARCH与Q-Q图用于检查误差分布和波动。d=0的选择针对均值结构，方差变化单独讨论。

## 5 开发期预测调整与区间

延迟预测按公式 beta×估计均值 + alpha×(原始预测−估计均值) 比较alpha为0/0.25/0.5/1、beta为0/0.5/1。开发区选定alpha={protocol['adjustment']['alpha_state']}、beta={protocol['adjustment']['beta_mean']}。

区间保留高斯预测区间，并按资产与日内位置，用开发绝对误差95%分位数校准经验区间。区间覆盖与宽度同时保存。

{repair_note}

## 6 共同测试与旧版对照

固定设置后，在169个日期逐日预测。每5天按已公布历史重新估计参数，系数更新与状态更新分开记录。所有方法使用相同真实可用记录。

最终{len(fits)}条系数拟合记录，{int((fits.status!='ok').sum())}条回退。原始标签、权重和各方法逐点预测保存在Parquet中，独立复算三项指标并检查行数、重复键、前十步因果更新和缺席日期状态。

{table(['与旧版相比','加权平方误差变化'],rows)}

旧版与新版的最终日期相同。本轮同时改变候选与可能选出的窗口，进一步分析单纯阶数效果应查看同窗口开发候选表。

## 7 课程十步案例与证据位置

沿用资产19，在日期1698时点957之后固定预测958—967，不读取这十点真值。参数截至1694估计，状态更新至1698时点957。表格、区间和评分见course_last10_case.csv及course_case_explanation.json。

- results/screen/window_trend_comparison.csv——窗口、均值和筛选模型。
- results/tune/candidate_per_asset.csv——同窗口的候选验证成绩。
- results/tune/selected_models.csv——两种信息规则下39资产各自配置。
- results/diagnostics/parameters.csv、diagnostics.csv、overparameterization.csv——参数、残差和双向扩阶。
- results/final/aggregate_metrics.csv、39资产中文结果.csv——整体和逐资产成绩。
- results/final/previous_version_comparison.csv、equal_asset_summary.csv——旧版对照与资产等权汇总。
- results/final/interval_comparison.csv、date_block_uncertainty.csv——区间与日期波动。
- audit_results.json——独立复核结论。

代码在src内，阶段配置在experiment_plan.json与frozen_protocol.json。完整运行入口为src/run_experiment.py，按screen、tune、freeze、diagnostics、final、audit、reports执行。
'''
    (folder/'实验过程报告.md').write_text(detail,encoding='utf-8')
    from matplotlib.ticker import MaxNLocator,FormatStrFormatter
    shown={'Zero':'Zero','Delayed_Selected':'Selected ARIMA','Delayed_Adjusted':'Adjusted ARIMA',
        'ImmediatePersistence':'Previous true value','Immediate_SameModel':'Same parameters','Immediate_Selected':'Selected ARIMA'}
    figure,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,methods,title in [(axes[0],['Zero','Delayed_Selected','Delayed_Adjusted'],'Next-day labels'),
        (axes[1],['ImmediatePersistence','Immediate_SameModel','Immediate_Selected'],'Immediate labels')]:
        values=scores.loc[methods,'weighted_R2']
        ax.barh([shown[name] for name in methods],values)
        ax.axvline(0,color='gray',lw=.8)
        ax.set(title=title,xlabel='Official weighted R2')
        for i,val in enumerate(values):ax.text(val,i,f' {val:.5f}',va='center')
        ax.margins(x=.2)
        if title=='Next-day labels':
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.4f'))
    figure.savefig(folder/'figures'/'final_comparison.png',dpi=150)
    plt.close(figure)
    dump(folder/'report_manifest.json',{'reports':['总体分析报告.md','实验过程报告.md'],
        'status':'complete','rows':audit['final_rows'],'all39_assets':True,
        'evaluation':'retrospective common re-evaluation'})
    print('REPORTS COMPLETE',flush=True)
