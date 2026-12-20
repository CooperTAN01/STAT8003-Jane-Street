from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf,pacf,adfuller,kpss
from statsmodels.stats.diagnostic import het_arch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import load,dump,window,fit_model,aggregate


def longest_run(y):
    good=np.isfinite(y);e=np.diff(np.r_[False,good,False].astype(int))
    a,b=np.flatnonzero(e==1),np.flatnonzero(e==-1)
    if not len(a):return np.array([])
    j=int(np.argmax(b-a));return y[a[j]:b[j]]


def inspect(result,y,p,q):
    raw=longest_run(y)[-5000:]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        adf=adfuller(raw,maxlag=20,autolag='AIC',result_object=False)
        kp=kpss(raw,regression='c',nlags='auto',result_object=False)
    values=np.asarray(result.resid).copy();values[~np.isfinite(y)]=np.nan;values[:max(30,result.loglikelihood_burn)]=np.nan
    e=longest_run(values);n=len(e);lags=[30,40,60,100]
    aa=acf(e,nlags=100,fft=True);kk=np.arange(1,101)
    qq=n*(n+2)*np.cumsum(aa[1:]**2/(n-kk))
    jb=stats.jarque_bera(e)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');arch=het_arch(e,nlags=10,ddof=p+q)
    row={'raw_test_n':len(raw),'adf_pvalue':float(adf[1]),'kpss_pvalue_reported':float(kp[1]),
        'residual_test_n':n,'residual_acf1':float(aa[1]),'residual_acf20':float(aa[20]),
        'JB_pvalue':float(jb.pvalue),'ARCH10_pvalue':float(arch[1]),
        'target_skewness':float(stats.skew(raw)),'target_excess_kurtosis':float(stats.kurtosis(raw)),
        'scope':'longest contiguous observed training segment; raw last5000; residual full segment after first30grid'}
    for lag in lags:
        row[f'LB{lag}_Q']=float(qq[lag-1]);row[f'LB{lag}_df']=lag-p-q
        row[f'LB{lag}_pvalue']=float(stats.chi2.sf(qq[lag-1],lag-p-q))
    row['LB_all_pass']=all(row[f'LB{k}_pvalue']>.05 for k in lags)
    row['target_JB_pvalue']=float(stats.jarque_bera(raw).pvalue)
    return row,e,raw


def diagnostics_job(args):
    folderstr,sid=args;folder=Path(folderstr);checkpoint=folder/'results'/'diagnostics'/'tasks'/f'symbol_{sid:02d}.json'
    if checkpoint.exists():return {'symbol':sid,'cached':True}
    protocol=load(folder/'frozen_protocol.json')
    chosen=[r for r in protocol['selected_dynamic_models'] if r['symbol_id']==sid]
    fitted={};fits=[];comparisons=[];diags=[];parameters=[]
    for spec in chosen:
        p,q=spec['p'],spec['q'];length=spec['window'];trend=spec['trend']
        train,_,_,_=window(folder,'development',sid,1530,length,0)
        for pp,qq,role in [(p,q,'base'),(p+1,q,'add_AR'),(p,q+1,'add_MA')]:
            key=(length,trend,pp,qq)
            if key not in fitted:
                result,record=fit_model(train,(pp,qq),trend,cov=True)
                record.update({'symbol_id':sid,'window':length,'training_last_date':1529,'role_first_seen':role})
                fitted[key]=(result,record);fits.append(record)
                for par in record.get('parameter_inference',[]):parameters.append({'symbol_id':sid,'window':length,'trend':trend,'p':pp,'q':qq,**par})
                if result is not None:
                    diagnostic,e,raw=inspect(result,train,pp,qq)
                    diags.append({'symbol_id':sid,'window':length,'trend':trend,'p':pp,'q':qq,**diagnostic})
                    if sid in [0,4,19] and role=='base':
                        fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
                        axes[0,0].plot(raw,lw=.5);axes[0,0].set(title='Training target: last contiguous segment',xlabel='Observation index')
                        for ax,vals,title in [(axes[0,1],acf(raw,nlags=40,fft=True),'Target ACF'),(axes[1,0],pacf(raw,nlags=40,method='ywm'),'Target PACF')]:
                            ax.stem(np.arange(1,41),vals[1:]);ax.set(title=title,xlabel='Lag')
                        stats.probplot(e,dist='norm',plot=axes[1,1]);axes[1,1].set_title('Training residual normal Q-Q')
                        fig.suptitle(f'Symbol {sid}: ARIMA({pp},0,{qq}), {length} dates, trend={trend}; development only')
                        figdir=folder/'figures';figdir.mkdir(exist_ok=True)
                        fig.savefig(figdir/f'diagnostics_s{sid}_{length}_{trend}_{spec["regime"]}.png',dpi=145);plt.close(fig)
        base=fitted[(length,trend,p,q)][1]
        for pp,qq,role in [(p+1,q,'add_AR'),(p,q+1,'add_MA')]:
            ext=fitted[(length,trend,pp,qq)][1]
            term=f'ar.L{pp}' if role=='add_AR' else f'ma.L{qq}'
            par=next((x for x in ext.get('parameter_inference',[]) if x['parameter']==term),{})
            comparisons.append({'symbol_id':sid,'regime':spec['regime'],'window':length,'trend':trend,
                'base_p':p,'base_q':q,'extension':role,'extended_p':pp,'extended_q':qq,
                'base_status':base['status'],'extended_status':ext['status'],
                'delta_AIC':ext.get('aic',np.nan)-base.get('aic',np.nan),
                'delta_BIC':ext.get('bic',np.nan)-base.get('bic',np.nan),
                'new_parameter':term,'new_estimate':par.get('estimate'),
                'new_standard_error':par.get('standard_error'),'new_pvalue':par.get('pvalue')})
    dump(checkpoint,{'symbol_id':sid,'fits':fits,'diagnostics':diags,'parameters':parameters,'overparameterization':comparisons})
    return {'symbol':sid,'fits':len(fits),'fallbacks':sum(x['status']!='ok' for x in fits)}


def combine_diagnostics(folder):
    target=folder/'results'/'diagnostics';jobs=[load(p) for p in sorted((target/'tasks').glob('*.json'))]
    for name in ['fits','diagnostics','parameters','overparameterization']:
        pd.DataFrame([r for j in jobs for r in j[name]]).to_csv(target/f'{name}.csv',index=False)
    d=pd.read_csv(target/'diagnostics.csv')
    summary={'fitted_models':sum(len(j['fits']) for j in jobs),'successful_diagnostics':len(d),
        'LB_all_pass':int(d.LB_all_pass.sum()),'JB_reject':int((d.JB_pvalue<.05).sum()),
        'ARCH_reject':int((d.ARCH10_pvalue<.05).sum()),
        'ADF_reject':int((d.adf_pvalue<.05).sum()),'KPSS_reject':int((d.kpss_pvalue_reported<.05).sum()),
        'training_last_date':1529,'test_data_used':False,
        'note':'includes base and overparameterized models; significance sensitive to large samples and misspecification; no claim of fully adequate model'}
    dump(target/'summary.json',summary);print('DIAGNOSTICS',summary,flush=True)
    protocol=load(folder/'frozen_protocol.json')
    correlations=[]
    for spec in protocol['selected_dynamic_models']:
        sid=spec['symbol_id']
        training,_,_,_=window(folder,'development',sid,1530,spec['window'],0)
        raw=longest_run(training)[-5000:]
        ac=acf(raw,nlags=100,fft=True)
        pa=pacf(raw,nlags=100,method='ywm')
        for lag in range(1,101):
            correlations.append({'symbol_id':sid,'regime':spec['regime'],'window':spec['window'],
                'trend':spec['trend'],'lag':lag,'ACF':float(ac[lag]),'PACF':float(pa[lag]),
                'approx_pointwise_band':float(1.96/np.sqrt(len(raw))),
                'training_last_date':1529,'sample_n':len(raw)})
        if sid==19:
            figure,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
            axes[0].plot(raw,lw=.6);axes[0].set(title='Training target',xlabel='Observation index')
            stats.probplot(raw,dist='norm',plot=axes[1]);axes[1].set_title('Target normal Q-Q')
            figure.savefig(folder/'figures'/f'target_distribution_s19_{spec["regime"]}.png',dpi=145)
            plt.close(figure)
    pd.DataFrame(correlations).to_csv(target/'identification_correlations.csv',index=False)

