"""Shared causal ARIMA experiment engine. Raw inputs are read-only."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from functools import lru_cache
import json
import time
import warnings
import hashlib
import numpy as np
import pandas as pd
import duckdb
from statsmodels.tsa.arima.model import ARIMA

STEPS=968
SCREEN_ORIGINS=[1160,1320,1480]
TUNE_ORIGINS=[1160,1200,1320,1360,1480,1500]
ORDERS={'Mean':(0,0),'AR1':(1,0),'AR2':(2,0),'MA1':(0,1),
        'ARMA11':(1,1),'ARMA21':(2,1),'ARMA12':(1,2),
        'MA19':(0,19),'MA20':(0,20),'MA25':(0,25),'MA26':(0,26)}
FINAL_FIRST=1530
FINAL_LAST=1698


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def enc(x):
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x).__name__)
    pending=path.with_name(path.name+'.tmp')
    pending.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=enc),encoding='utf-8')
    pending.replace(path)


def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))


@lru_cache(maxsize=2)
def asset_arrays(folder,split,symbol):
    with np.load(Path(folder)/'cache'/split/f'symbol_{symbol:02d}.npz') as f:
        return int(f['first']),f['y'].astype(float),f['w'].astype(float)


def window(folder,split,symbol,origin,length,days):
    first,y,w=asset_arrays(str(folder),split,symbol)
    a=origin-length-first;b=origin-first;c=b+days
    if a<0 or c>len(y):raise ValueError('Requested grid outside prepared data')
    return y[a:b].ravel(),y[b:c].copy(),w[b:c].copy(),y[b-1].copy()


def fit_model(y,order,trend,cov=False):
    if order[1]>=19:
        from high_order import fit_high_order
        return fit_high_order(y,order,trend,cov)
    begin=time.time();p,q=order;observed=y[np.isfinite(y)]
    record={'p':p,'d':0,'q':q,'trend':trend,'observed_n':len(observed),
            'grid_n':len(y),'missing_n':int(np.isnan(y).sum())}
    if len(observed)<500:
        return None,{**record,'status':'fallback','reason':'insufficient_history','seconds':time.time()-begin}
    with warnings.catch_warnings(record=True) as warnings_seen:
        warnings.simplefilter('always')
        model=ARIMA(y,order=(p,0,q),trend=trend,enforce_stationarity=True,
                    enforce_invertibility=True,concentrate_scale=False)
        attempts=[];r=None
        try:
            if p==q==0:
                mu=float(observed.mean()) if trend=='c' else 0.
                var=max(float(np.mean((observed-mu)**2)),1e-8)
                params=[mu,var] if trend=='c' else [var]
                r=model.filter(params,cov_type='opg' if cov else 'none')
                attempts.append({'method':'analytic_Gaussian_mean_variance','converged':True})
            else:
                r=model.fit(method_kwargs={'maxiter':200,'disp':False},cov_type='opg' if cov else 'none')
                attempts.append({'method':'lbfgs','converged':bool(r.mle_retvals.get('converged',False)),
                    'iterations':int(r.mle_retvals.get('iterations',-1)),'warnflag':int(r.mle_retvals.get('warnflag',-1))})
                if not attempts[-1]['converged']:
                    warm=r.params if np.isfinite(r.params).all() else None
                    alternative=model.fit(start_params=warm,method_kwargs={'method':'powell','maxiter':120,'disp':False},
                        cov_type='opg' if cov else 'none')
                    attempts.append({'method':'powell_retry','converged':bool(alternative.mle_retvals.get('converged',False)),
                        'iterations':int(alternative.mle_retvals.get('iterations',-1)),'warnflag':int(alternative.mle_retvals.get('warnflag',-1))})
                    if attempts[-1]['converged']:r=alternative
                    else:r=None
            if r is None or not np.isfinite(r.params).all():raise RuntimeError('no_converged_finite_estimate')
            record.update({'status':'ok','reason':'','params':dict(zip(r.param_names,map(float,r.params))),
                'aic':float(r.aic),'aicc':float(r.aicc),'bic':float(r.bic),'llf':float(r.llf),
                'min_AR_root':float(np.min(abs(r.arroots))) if len(r.arroots) else None,
                'min_MA_root':float(np.min(abs(r.maroots))) if len(r.maroots) else None})
            if cov:
                record['parameter_inference']=[{'parameter':n,'estimate':float(r.params[i]),
                    'standard_error':float(r.bse[i]),'pvalue':float(r.pvalues[i])} for i,n in enumerate(r.param_names)]
        except Exception as exc:
            r=None;record.update({'status':'fallback','reason':type(exc).__name__+': '+str(exc)})
        record['attempts']=attempts
        record['warnings']=sorted(set(str(w.message) for w in warnings_seen))
    record['seconds']=time.time()-begin
    return r,record


def simulate(result,ytrain,days_y,trend):
    """One set of coefficients, two feedback regimes; no smoothing is used.

    get_forecast uses yesterday's filter. extend.fittedvalues are causal priors:
    today's previous observations enter only the immediate-feedback predictions.
    The end-of-day filter can be used tomorrow in BOTH regimes.
    """
    observed=ytrain[np.isfinite(ytrain)]
    mu=float(result.params[result.param_names.index('const')]) if result is not None and 'const' in result.param_names else (
        float(observed.mean()) if trend=='c' and len(observed) else 0.)
    fallback=result is None
    out={k:[] for k in ['delay','immediate','sd_delay','sd_immediate','fallback']}
    state=result
    for values in days_y:
        if state is None:
            pd_=np.full(STEPS,mu);pi=pd_.copy()
            sd=np.full(STEPS,np.nan);si=sd.copy();bad=np.ones(STEPS,dtype=bool)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fc=state.get_forecast(STEPS)
                pd_=np.asarray(fc.predicted_mean).copy()
                sd=np.sqrt(np.maximum(np.asarray(fc.var_pred_mean),1e-12))
                if not np.isfinite(sd).all():
                    from high_order import forecast_standard_deviation
                    sd=forecast_standard_deviation(state, STEPS)
                # This filtering pass returns one-step PRIOR predictions, not smoothed estimates.
                from high_order import continue_state
                next_state=continue_state(state, values)
                pi=np.asarray(next_state.fittedvalues).copy()
                si=np.sqrt(np.maximum(next_state.filter_results.forecasts_error_cov[0,0],1e-12))
            if not (np.isfinite(pd_).all() and np.isfinite(pi).all()):
                raise RuntimeError('Nonfinite forecast; stop instead of hiding pipeline error')
            if not np.isclose(pd_[0],pi[0],atol=1e-7,rtol=1e-6):raise AssertionError('First step feedback mismatch')
            state=next_state;bad=np.zeros(STEPS,dtype=bool)
        for name,value in [('delay',pd_),('immediate',pi),('sd_delay',sd),('sd_immediate',si),('fallback',bad)]:
            out[name].append(value)
    out={k:np.array(v) for k,v in out.items()};out['mu']=mu
    return out


def metric(y,w,pred,lo=None,hi=None,fallback=None):
    ok=np.isfinite(y)&np.isfinite(w)&(w>0)
    a=y[ok];b=pred[ok];ww=w[ok];err=a-b
    valid=np.zeros(len(a),dtype=bool) if lo is None else np.isfinite(lo[ok])&np.isfinite(hi[ok])
    covered=0;width=0.
    if valid.any():
        l=lo[ok][valid];h=hi[ok][valid];covered=int(((a[valid]>=l)&(a[valid]<=h)).sum());width=float((h-l).sum())
    return {'n':len(a),'weight_sum':float(ww.sum()),'ae':float(abs(err).sum()),'se':float((err**2).sum()),
        'wse':float((ww*err**2).sum()),'wy2':float((ww*a*a).sum()),
        'interval_n':int(valid.sum()),'covered_n':covered,'interval_width_sum':width,
        'fallback_n':int(fallback[ok].sum()) if fallback is not None else 0}


SUMCOLS=['n','weight_sum','ae','se','wse','wy2','interval_n','covered_n','interval_width_sum','fallback_n']


def aggregate(frame,groups):
    if not len(frame):return frame
    t=frame.groupby(groups,dropna=False,observed=True)[SUMCOLS].sum().reset_index()
    t['MAE']=t.ae/t.n;t['RMSE']=np.sqrt(t.se/t.n)
    t['weighted_RMSE']=np.sqrt(t.wse/t.weight_sum)
    t['weighted_R2']=1-t.wse/t.wy2.replace(0,np.nan)
    t['coverage95']=t.covered_n/t.interval_n.replace(0,np.nan)
    t['mean_interval_width']=t.interval_width_sum/t.interval_n.replace(0,np.nan)
    return t


def prepare_cache(root,folder,split):
    cache=folder/'cache'/split;done=cache/'audit.json'
    if done.exists():return load(done)
    cache.mkdir(parents=True,exist_ok=True)
    con=duckdb.connect();con.execute("SET memory_limit='2GB'");con.execute('SET threads=4')
    if split=='development':
        files=[str(root/'raw_data'/'train.parquet'/f'partition_id={i}'/'part-0.parquet') for i in [6,7,8]]
        first,last=1100,1529
    else:
        if not (folder/'frozen_protocol.json').exists():raise RuntimeError('Final data blocked until protocol is frozen')
        files=[str(root/'raw_data'/'train.parquet'/f'partition_id={i}'/'part-0.parquet') for i in [8,9]]
        first,last=1470,1698
    con.read_parquet(files,hive_partitioning=False).create_view('raw')
    narrow=cache/'narrow.parquet'
    con.sql(f'SELECT date_id,time_id,symbol_id,weight,responder_6 FROM raw WHERE date_id BETWEEN {first} AND {last}').write_parquet(str(narrow),compression='zstd')
    con.read_parquet(str(narrow)).create_view('small')
    audit={'split':split,'first_date':first,'last_date':last,'source_files':files,'symbols':[],
        'raw_modified':False,'sealed_test_read':split=='final','raw_row_count':0}
    for sid in range(39):
        df=con.execute('SELECT date_id,time_id,weight,responder_6 FROM small WHERE symbol_id=? ORDER BY date_id,time_id',[sid]).fetchdf()
        if df.duplicated(['date_id','time_id']).any():raise ValueError('Duplicate keys')
        if not np.isfinite(df[['weight','responder_6']].to_numpy()).all():raise ValueError('Invalid targets or weights')
        if not (df.weight>0).all():raise ValueError('Invalid weights')
        counts=df.groupby('date_id').time_id.agg(['size','min','max','nunique'])
        if not ((counts['size']==968)&(counts['min']==0)&(counts['max']==967)&(counts['nunique']==968)).all():raise ValueError('Partial-day grid must be reviewed')
        y=np.full((last-first+1,STEPS),np.nan,dtype=np.float32);w=y.copy()
        ix=df.date_id.to_numpy(int)-first;it=df.time_id.to_numpy(int)
        y[ix,it]=df.responder_6;w[ix,it]=df.weight
        np.savez_compressed(cache/f'symbol_{sid:02d}.npz',first=first,y=y,w=w)
        audit['symbols'].append({'symbol_id':sid,'rows':len(df),'dates':len(counts)})
        audit['raw_row_count']+=len(df)
    dump(done,audit);con.close();return audit


def candidate_job(args):
    folderstr,stage,origin,sid,length,trend,model_names=args
    folder=Path(folderstr);key=f'o{origin}_s{sid:02d}_w{length}_{trend}'
    checkpoint=folder/'results'/stage/'tasks'/f'{key}.json'
    existing=load(checkpoint) if checkpoint.exists() else {'fits':[], 'metrics':[]}
    complete={r['model'] for r in existing['fits']}
    if all(name in complete for name in model_names):
        return {'key':key,'cached':True,'fits':len(existing['fits'])}
    t0=time.time();y,yy,ww,previous=window(folder,'development',sid,origin,length,5)
    fits=existing['fits'];rows=existing['metrics']
    savedir=folder/'results'/stage/'predictions';savedir.mkdir(parents=True,exist_ok=True)
    for modelname in model_names:
        if modelname in complete:continue
        from plus_analysis import seed_from_history
        seed_from_history(folder,stage,origin,sid,length,trend,modelname,y)
        result,record=fit_model(y,ORDERS[modelname],trend)
        sim=simulate(result,y,yy,trend)
        candidate=f'w{length}_{trend}_{modelname}'
        from plus_analysis import training_diagnostics
        record.update(training_diagnostics(result,y,ORDERS[modelname]))
        record.update({'origin':origin,'symbol_id':sid,'window':length,'model':modelname,'candidate':candidate})
        fits.append(record)
        np.savez_compressed(savedir/f'{key}_{modelname}.npz',
            delay=sim['delay'].astype(np.float32),immediate=sim['immediate'].astype(np.float32),
            sd_delay=sim['sd_delay'].astype(np.float32),sd_immediate=sim['sd_immediate'].astype(np.float32),
            fallback=sim['fallback'],mu=sim['mu'])
        for regime in ['delay','immediate']:
            pp=sim[regime];sd=sim['sd_'+regime]
            for d in range(5):
                rows.append({'origin':origin,'date_id':origin+d,'symbol_id':sid,'window':length,
                    'trend':trend,'model':modelname,'candidate':candidate,'regime':regime,
                    **metric(yy[d],ww[d],pp[d],pp[d]-1.96*sd[d],pp[d]+1.96*sd[d],sim['fallback'][d])})
    dump(checkpoint,{'key':key,'fits':fits,'metrics':rows,'seconds':time.time()-t0})
    return {'key':key,'cached':False,'fits':len(fits),'fallbacks':sum(f['status']!='ok' for f in fits),'seconds':time.time()-t0}


def collect(folder,stage):
    values=[load(p) for p in sorted((folder/'results'/stage/'tasks').glob('*.json'))]
    metrics=pd.DataFrame([r for v in values for r in v['metrics']]);fits=pd.DataFrame([r for v in values for r in v['fits']])
    target=folder/'results'/stage;target.mkdir(exist_ok=True,parents=True)
    metrics.to_csv(target/'daily_metrics.csv',index=False)
    fits.to_csv(target/'fits.csv',index=False)
    return metrics,fits


def read_candidate(folder,stage,origin,sid,length,trend,name):
    key=f'o{origin}_s{sid:02d}_w{length}_{trend}_{name}.npz'
    with np.load(folder/'results'/stage/'predictions'/key) as f:return {n:f[n].copy() for n in f.files}


def baselines(ytrain,days_y,previous,mean_window_y=None):
    reference=ytrain if mean_window_y is None else mean_window_y
    mu=float(np.nanmean(reference))
    finite=np.flatnonzero(np.isfinite(ytrain));last=float(ytrain[finite[-1]]) if len(finite) else 0.
    out={n:[] for n in ['Zero','TrainingMean','PreviousDaySameTime','LastPublishedValue','ImmediatePersistence']}
    for current in days_y:
        out['Zero'].append(np.zeros(STEPS));out['TrainingMean'].append(np.full(STEPS,mu))
        out['PreviousDaySameTime'].append(np.where(np.isfinite(previous),previous,0.))
        out['LastPublishedValue'].append(np.full(STEPS,last))
        shifted=np.r_[last,current[:-1]]
        # Whole missing dates remain on the grid; fill only this legal baseline's prediction, not targets.
        shifted=np.where(np.isfinite(shifted),shifted,last)
        out['ImmediatePersistence'].append(shifted)
        previous=current
        finite=np.flatnonzero(np.isfinite(current))
        if len(finite):last=float(current[finite[-1]])
    return {k:np.asarray(v) for k,v in out.items()}


def code_hash(folder):
    names=['core.py','analysis_stage.py','final_stage.py','run_experiment.py','check_protocol.py']
    return {name:hashlib.sha256((folder/'src'/name).read_bytes()).hexdigest() for name in names}
