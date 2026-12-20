from pathlib import Path
from datetime import datetime
import math
import json
import numpy as np
import pandas as pd
from core import (load,dump,collect,aggregate,candidate_job,SCREEN_ORIGINS,TUNE_ORIGINS,ORDERS,
                  read_candidate,window,metric,baselines,code_hash)


def screen_summary(folder):
    daily,fits=collect(folder,'screen')
    summary=aggregate(daily,['regime','window','trend','model'])
    summary.to_csv(folder/'results'/'screen'/'window_trend_comparison.csv',index=False)
    choices={}
    for regime in ['delay','immediate']:
        r=summary[summary.regime==regime].sort_values(['wse','window','trend']).iloc[0]
        choices[regime]={'window':int(r.window),'trend':r.trend,'weighted_R2':float(r.weighted_R2),
            'screen_model':r.model,'criterion':'pooled development weighted squared error; all39 assets,15dates; ARMA11 and MA20'}
    dump(folder/'results'/'screen'/'choices.json',choices)
    print('SCREEN CHOICES',json.dumps(choices),flush=True)
    print(summary[['regime','window','trend','model','weighted_R2','fallback_n']].to_string(index=False),flush=True)


def tuning_jobs(folder):
    choices=load(folder/'results'/'screen'/'choices.json')
    settings={}
    for r in choices.values():settings[(r['window'],r['trend'])]=list(ORDERS)
    settings.setdefault((20,'c'),['ARMA11'])
    jobs=[(str(folder),'tune',o,s,w,t,models) for o in TUNE_ORIGINS for s in range(39)
            for (w,t),models in sorted(settings.items())]
    from plus_analysis import reuse_screen_models
    reuse_screen_models(folder,jobs)
    return jobs


def tune_summary(folder):
    daily,fits=collect(folder,'tune')
    by_asset=aggregate(daily,['regime','symbol_id','window','trend','model','candidate'])
    by_asset.to_csv(folder/'results'/'tune'/'candidate_per_asset.csv',index=False)
    aggregate(daily,['regime','window','trend','model','candidate']).to_csv(folder/'results'/'tune'/'candidate_aggregate.csv',index=False)
    choices=load(folder/'results'/'screen'/'choices.json');selected=[]
    for regime,setting in choices.items():
        for sid in range(39):
            options=by_asset[(by_asset.regime==regime)&(by_asset.symbol_id==sid)&
                (by_asset.window==setting['window'])&(by_asset.trend==setting['trend'])&(by_asset.model!='Mean')].copy()
            status=fits[(fits.symbol_id==sid)&(fits.window==setting['window'])&(fits.trend==setting['trend'])]
            eligible=status.groupby('model').status.apply(lambda x:(x=='ok').sum())
            good=eligible[eligible>=math.ceil(.8*len(TUNE_ORIGINS))].index
            options=options[options.model.isin(good)]
            if options.empty:raise RuntimeError('No stable dynamic model; explicit fallback selection needed')
            best=float(options.wse.min())
            # A tiny predictive difference is not a reason to choose a higher-order model.
            near=options[options.wse<=best*1.0005].copy()
            near['complexity']=near.model.map(lambda n:sum(ORDERS[n]))
            row=near.sort_values(['complexity','wse','model']).iloc[0]
            selected.append({'regime':regime,'symbol_id':sid,'window':int(row.window),'trend':row.trend,
                'model':row.model,'candidate':row.candidate,'p':ORDERS[row.model][0],'q':ORDERS[row.model][1],
                'validation_weighted_R2':float(row.weighted_R2),'selection':'dynamic models only; within0.05%of minimum WSE prefer lower order'})
    pd.DataFrame(selected).to_csv(folder/'results'/'tune'/'selected_models.csv',index=False)
    print('SELECTED STRUCTURES',pd.DataFrame(selected).groupby(['regime','window','trend','model']).size().to_string(),flush=True)


def freeze_protocol(folder):
    if (folder/'frozen_protocol.json').exists():
        print('Protocol already frozen; refusing to overwrite.',flush=True);return
    selections=pd.read_csv(folder/'results'/'tune'/'selected_models.csv')
    sel={(r.regime,int(r.symbol_id)):r for r in selections.itertuples()}
    adjustment=[]
    # Fit a single adjustment rule across all assets instead of optimizing 39 noisy rules.
    for alpha in [0,.25,.5,1]:
        for beta in [0,.5,1]:
            rows=[]
            for sid in range(39):
                r=sel[('delay',sid)]
                for origin in TUNE_ORIGINS:
                    sim=read_candidate(folder,'tune',origin,sid,r.window,r.trend,r.model)
                    _,y,w,_=window(folder,'development',sid,origin,r.window,5)
                    pred=beta*float(sim['mu'])+alpha*(sim['delay']-float(sim['mu']))
                    rows.append(metric(y,w,pred))
            total={k:sum(x[k] for x in rows) for k in rows[0]}
            adjustment.append({'alpha_state':alpha,'beta_mean':beta,**total,'weighted_R2':1-total['wse']/total['wy2']})
    adjustments=pd.DataFrame(adjustment).sort_values(['wse','alpha_state','beta_mean'])
    adjustments.to_csv(folder/'results'/'tune'/'boundary_shrink_comparison.csv',index=False)
    best=adjustments.iloc[0];alpha=float(best.alpha_state);beta=float(best.beta_mean)
    # Data for interval calibration are selected-model development errors, NOT final targets.
    calibration=[];daily=[];examples=[]
    bands=[(0,10,'001-010'),(10,100,'011-100'),(100,484,'101-484'),(484,968,'485-968')]
    for sid in range(39):
        rd=sel[('delay',sid)];ri=sel[('immediate',sid)]
        samples={method:{label:[] for _,_,label in bands} for method in ['Delayed_Adjusted','Immediate_Selected']}
        for origin in TUNE_ORIGINS:
            d=read_candidate(folder,'tune',origin,sid,rd.window,rd.trend,rd.model)
            i=read_candidate(folder,'tune',origin,sid,ri.window,ri.trend,ri.model)
            _,y,w,prev=window(folder,'development',sid,origin,rd.window,5)
            y20,_,_,_=window(folder,'development',sid,origin,20,5)
            original=read_candidate(folder,'tune',origin,sid,20,'c','ARMA11')
            pp={'Delayed_Selected':d['delay'],'Delayed_Adjusted':beta*float(d['mu'])+alpha*(d['delay']-float(d['mu'])),
                'Immediate_SameModel':d['immediate'],'Immediate_Selected':i['immediate'],'Phase1_ARMA11':original['delay']}
            yy,_,_,_=window(folder,'development',sid,origin,max(20,int(rd.window)),5)
            pp.update(baselines(yy,y,prev,y20))
            sds={'Delayed_Selected':d['sd_delay'],'Immediate_SameModel':d['sd_immediate'],
                'Immediate_Selected':i['sd_immediate'],'Phase1_ARMA11':original['sd_delay']}
            for method,pred in pp.items():
                for offset in range(5):
                    sd=sds.get(method)
                    low=None if sd is None else pred[offset]-1.96*sd[offset]
                    high=None if sd is None else pred[offset]+1.96*sd[offset]
                    daily.append({'origin':origin,'date_id':origin+offset,'symbol_id':sid,'method':method,
                        **metric(y[offset],w[offset],pred[offset],low,high)})
            for method in samples:
                errors=np.abs(y-pp[method])
                for a,b,label in bands:
                    part=errors[:,a:b].ravel();samples[method][label].extend(part[np.isfinite(part)].tolist())
        for method,labels in samples.items():
            for label,values in labels.items():
                calibration.append({'symbol_id':sid,'method':method,'band':label,'absolute_error_q95':float(np.quantile(values,.95)),
                    'calibration_n':len(values),'source':'selected-model development errors; empirical, no iid/conformal guarantee'})
    pd.DataFrame(calibration).to_csv(folder/'results'/'tune'/'interval_calibration.csv',index=False)
    day=pd.DataFrame(daily);day.to_csv(folder/'results'/'tune'/'selected_daily_metrics.csv',index=False)
    aggregate(day,['method']).to_csv(folder/'results'/'tune'/'selected_aggregate_metrics.csv',index=False)
    aggregate(day,['symbol_id','method']).to_csv(folder/'results'/'tune'/'selected_per_asset_metrics.csv',index=False)
    protocol={'created_at':datetime.now().isoformat(),'status':'configuration_frozen_for_common_re_evaluation',
        'final_dates_previously_inspected':True,
        'test_date_ids':[1530,1698],'refit_every_calendar_date_ids':5,'update_state_every_date':True,
        'selected_dynamic_models':selections.to_dict('records'),'adjustment':{'alpha_state':alpha,'beta_mean':beta,
            'formula':'beta*mu + alpha*(raw_delayed_forecast-mu)',
            'meaning':'alpha=0 removes yesterday short-term state; beta=0 removes estimated mean; both0 yields Zero exactly'},
        'interval_calibration':calibration,'selection_uses_final_test':False,
        'baseline_window':20,'comparison_original':{'order':[1,0,1],'trend':'c','window':20},
        'bootstrap':{'replicates':1000,'block_length_dates':10,'seed':8003},
        'source_hashes_at_freeze':code_hash(folder)}
    dump(folder/'frozen_protocol.json',protocol)
    print('FROZEN ADJUSTMENT',protocol['adjustment'],flush=True)
    print(aggregate(day,['method'])[['method','MAE','RMSE','weighted_R2']].to_string(index=False),flush=True)
