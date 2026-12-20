from pathlib import Path
import json
import time
import hashlib
import numpy as np
import pandas as pd
import duckdb
from core import (load,dump,window,fit_model,simulate,metric,aggregate,baselines,STEPS,code_hash)

METHODS=['Zero','TrainingMean','PreviousDaySameTime','LastPublishedValue','ImmediatePersistence',
         'Phase1_ARMA11','Delayed_Selected','Delayed_Adjusted','Immediate_SameModel','Immediate_Selected']
BANDS=[(0,10,'001-010'),(10,100,'011-100'),(100,484,'101-484'),(484,968,'485-968')]


def final_job(args):
    folderstr,origin,sid,days=args
    folder=Path(folderstr);target=folder/'results'/'final'/'tasks'/f'symbol_{sid:02d}'
    checkpoint=target/f'block_{origin}.json'
    if checkpoint.exists():return {'origin':origin,'symbol':sid,'cached':True}
    start=time.time();protocol=load(folder/'frozen_protocol.json')
    selected={x['regime']:x for x in protocol['selected_dynamic_models'] if x['symbol_id']==sid}
    rd=selected['delay'];ri=selected['immediate']
    keys={(rd['window'],rd['trend'],rd['p'],rd['q']),
          (ri['window'],ri['trend'],ri['p'],ri['q']),(20,'c',1,1)}
    outputs={};fits=[]
    for length,trend,p,q in sorted(keys):
        train,y,w,previous=window(folder,'final',sid,origin,length,days)
        from plus_analysis import seed_from_history
        from core import ORDERS
        modelname=next((name for name,order in ORDERS.items() if order==(p,q)),None)
        if modelname:seed_from_history(folder,'final',origin,sid,length,trend,modelname,train)
        result,rec=fit_model(train,(p,q),trend)
        sim=simulate(result,train,y,trend)
        outputs[(length,trend,p,q)]=sim
        rec.update({'origin':origin,'symbol_id':sid,'window':length});fits.append(rec)
    sd=outputs[(rd['window'],rd['trend'],rd['p'],rd['q'])]
    si=outputs[(ri['window'],ri['trend'],ri['p'],ri['q'])]
    original=outputs[(20,'c',1,1)]
    common_train,y,w,previous=window(folder,'final',sid,origin,max(20,rd['window'],ri['window']),days)
    train20,_,_,_=window(folder,'final',sid,origin,20,days)
    alpha=protocol['adjustment']['alpha_state'];beta=protocol['adjustment']['beta_mean']
    pp={'Phase1_ARMA11':original['delay'],'Delayed_Selected':sd['delay'],
        'Delayed_Adjusted':beta*float(sd['mu'])+alpha*(sd['delay']-float(sd['mu'])),
        'Immediate_SameModel':sd['immediate'],'Immediate_Selected':si['immediate']}
    pp.update(baselines(common_train,y,previous,train20))
    gaussian={'Phase1_ARMA11':original['sd_delay'],'Delayed_Selected':sd['sd_delay'],
              'Immediate_SameModel':sd['sd_immediate'],'Immediate_Selected':si['sd_immediate']}
    failure={'Phase1_ARMA11':original['fallback'],'Delayed_Selected':sd['fallback'],
             'Delayed_Adjusted':sd['fallback'],'Immediate_SameModel':sd['fallback'],
             'Immediate_Selected':si['fallback']}
    if alpha==0 and beta==0:
        # This frozen policy is literally Zero and does not depend on a successful dynamic fit.
        failure['Delayed_Adjusted']=np.zeros_like(sd['fallback'])
    intervals={name:(pp[name]-1.96*value,pp[name]+1.96*value) for name,value in gaussian.items()}
    calibration={(r['method'],r['band']):r['absolute_error_q95'] for r in protocol['interval_calibration'] if r['symbol_id']==sid}
    empirical={}
    for name in ['Delayed_Adjusted','Immediate_Selected']:
        widths=np.zeros(STEPS)
        for a,b,label in BANDS:widths[a:b]=calibration[(name,label)]
        empirical[name]=(pp[name]-widths[None,:],pp[name]+widths[None,:])
    intervals['Delayed_Adjusted']=empirical['Delayed_Adjusted']
    metrics=[];bands=[];interval_metrics=[];rows=[];information=[]
    last_positions=np.flatnonzero(np.isfinite(common_train));last_known=int(last_positions[-1]) if len(last_positions) else None
    first_training_date=origin-max(20,rd['window'],ri['window'])
    for offset in range(days):
        date=origin+offset;valid=np.isfinite(y[offset])&np.isfinite(w[offset])
        tids=np.flatnonzero(valid)
        one={'origin':np.full(len(tids),origin,dtype=np.int16),'date_id':np.full(len(tids),date,dtype=np.int16),
             'time_id':tids.astype(np.int16),'symbol_id':np.full(len(tids),sid,dtype=np.int8),
             'actual':y[offset,valid].astype(np.float32),'weight':w[offset,valid].astype(np.float32)}
        if last_known is not None:one['steps_since_last_published_target']=(tids+(date-first_training_date)*STEPS-last_known).astype(np.int32)
        for name,pred in pp.items():
            low,high=intervals.get(name,(None,None))
            fl=failure.get(name)
            kwargs=(None if low is None else low[offset],None if high is None else high[offset],None if fl is None else fl[offset])
            metrics.append({'origin':origin,'date_id':date,'symbol_id':sid,'method':name,**metric(y[offset],w[offset],pred[offset],*kwargs)})
            for a,b,label in BANDS:
                kk=[None if x is None else x[a:b] for x in kwargs]
                bands.append({'origin':origin,'date_id':date,'symbol_id':sid,'method':name,'band':label,
                    **metric(y[offset,a:b],w[offset,a:b],pred[offset,a:b],*kk)})
            one['P_'+name]=pred[offset,valid].astype(np.float32)
            if low is not None:
                one['L_'+name]=low[offset,valid].astype(np.float32);one['U_'+name]=high[offset,valid].astype(np.float32)
            if fl is not None:one['F_'+name]=fl[offset,valid]
        for name in ['Delayed_Adjusted','Immediate_Selected']:
            choices={'Empirical':empirical[name]}
            if name in gaussian:choices['Gaussian']=intervals[name]
            for kind,(low,high) in choices.items():
                for a,b,label in [(0,STEPS,'ALL')]+BANDS:
                    interval_metrics.append({'date_id':date,'symbol_id':sid,'method':name,'interval_type':kind,'band':label,
                        **metric(y[offset,a:b],w[offset,a:b],pp[name][offset,a:b],low[offset,a:b],high[offset,a:b])})
            if name=='Immediate_Selected':
                one['LE_'+name]=empirical[name][0][offset,valid].astype(np.float32)
                one['UE_'+name]=empirical[name][1][offset,valid].astype(np.float32)
        rows.append(pd.DataFrame(one))
        information.append({'date_id':date,'symbol_id':sid,'delayed_label_max_date':date-1,
            'immediate_uses_only_past_positions':True,'coefficient_refit':offset==0,'refit_training_last_date':origin-1,
            'scored_rows':len(tids)})
        finite=np.flatnonzero(np.isfinite(y[offset]))
        if len(finite):last_known=(date-first_training_date)*STEPS+int(finite[-1])
    frame=pd.concat(rows,ignore_index=True)
    for name in pp:
        if not np.isfinite(frame['P_'+name]).all():raise ValueError('Nonfinite saved prediction')
    pred_dir=folder/'results'/'final'/'predictions'/f'symbol_{sid:02d}';pred_dir.mkdir(parents=True,exist_ok=True)
    con=duckdb.connect();con.execute('SET threads=1');con.from_df(frame).write_parquet(str(pred_dir/f'block_{origin}.parquet'),compression='zstd');con.close()
    dump(checkpoint,{'origin':origin,'symbol_id':sid,'fits':fits,'metrics':metrics,'bands':bands,
        'interval_metrics':interval_metrics,'information':information,'seconds':time.time()-start})
    return {'origin':origin,'symbol':sid,'fits':len(fits),'rows':len(frame),'fallback_fits':sum(r['status']!='ok' for r in fits),
        'seconds':time.time()-start}


def final_summary(folder):
    target=folder/'results'/'final';jobs=[load(p) for p in sorted((target/'tasks').glob('symbol_*/*.json'))]
    daily=pd.DataFrame([r for j in jobs for r in j['metrics']]);daily.to_csv(target/'daily_asset_metrics.csv',index=False)
    for filename,groups in [('aggregate_metrics.csv',['method']),('per_asset_metrics.csv',['symbol_id','method']),
                             ('per_date_metrics.csv',['date_id','method'])]:
        aggregate(daily,groups).to_csv(target/filename,index=False)
    bands=pd.DataFrame([r for j in jobs for r in j['bands']])
    aggregate(bands,['method','band']).to_csv(target/'horizon_metrics.csv',index=False)
    intervals=pd.DataFrame([r for j in jobs for r in j['interval_metrics']])
    aggregate(intervals,['method','interval_type','band']).to_csv(target/'interval_comparison.csv',index=False)
    pd.DataFrame([r for j in jobs for r in j['fits']]).to_csv(target/'fits.csv',index=False)
    pd.DataFrame([r for j in jobs for r in j['information']]).to_csv(target/'information_audit.csv',index=False)
    # Paired date-block bootstrap: every asset and method moves with its calendar date.
    dd=aggregate(daily,['date_id','method'])
    dates=sorted(dd.date_id.unique());methods=sorted(dd.method.unique())
    wse=dd.pivot(index='date_id',columns='method',values='wse').reindex(index=dates,columns=methods).to_numpy()
    wy2=dd.pivot(index='date_id',columns='method',values='wy2').reindex(index=dates,columns=methods).to_numpy()
    n=len(dates);rng=np.random.default_rng(8003);samples=[]
    for _ in range(1000):
        starts=rng.integers(0,n,size=int(np.ceil(n/10)))
        indexes=np.concatenate([(np.arange(10)+s)%n for s in starts])[:n]
        samples.append(1-wse[indexes].sum(axis=0)/wy2[indexes].sum(axis=0))
    samples=np.asarray(samples);ci=[]
    for i,name in enumerate(methods):
        ci.append({'method':name,'weighted_R2':float(1-wse[:,i].sum()/wy2[:,i].sum()),
            'bootstrap_low95':float(np.quantile(samples[:,i],.025)),'bootstrap_high95':float(np.quantile(samples[:,i],.975)),
            'block_dates':10,'replicates':1000,'note':'paired circular moving date blocks; all assets resampled together; approximate uncertainty'})
    pd.DataFrame(ci).to_csv(target/'date_block_uncertainty.csv',index=False)
    differences=[]
    for a,b,label in [('Delayed_Adjusted','Delayed_Selected','adjustment_effect'),
                      ('Immediate_SameModel','Delayed_Selected','feedback_effect_same_coefficients'),
                      ('Immediate_Selected','Immediate_SameModel','retuning_effect_after_feedback_change')]:
        ia,ib=methods.index(a),methods.index(b);delta=samples[:,ia]-samples[:,ib]
        observed=(1-wse[:,ia].sum()/wy2[:,ia].sum())-(1-wse[:,ib].sum()/wy2[:,ib].sum())
        differences.append({'comparison':label,'method_a':a,'method_b':b,'R2_difference':float(observed),
            'bootstrap_low95':float(np.quantile(delta,.025)),'bootstrap_high95':float(np.quantile(delta,.975)),
            'note':'paired date-block difference; feedback effect is not a fair algorithm ranking'})
    pd.DataFrame(differences).to_csv(target/'paired_differences.csv',index=False)
    metrics=aggregate(daily,['method']);print(metrics[['method','n','MAE','RMSE','weighted_R2','coverage95','fallback_n']].to_string(index=False),flush=True)
    dump(folder/'final_completed.json',{'tasks':len(jobs),'date_count':len(dates),'test_first':min(dates),'test_last':max(dates),
        'validation_used_for_selection':True,'test_used_for_selection':False,
        'frozen_protocol_sha256':hashlib.sha256((folder/'frozen_protocol.json').read_bytes()).hexdigest()})
