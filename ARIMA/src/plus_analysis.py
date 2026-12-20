from pathlib import Path
import numpy as np
from scipy import stats
from statsmodels.tsa.stattools import acf


def seed_from_history(folder,stage,origin,sid,length,trend,modelname,y):
    from core import load,ORDERS
    from high_order import seed_high_order
    if ORDERS[modelname][1]<19:
        return
    checks=[]
    if stage=='final':
        checks=[Path(folder)/'results'/'final'/'tasks'/f'symbol_{sid:02d}'/f'block_{origin-5}.json']
    else:
        for win in [length,20,10,60]:
            if win>length:continue
            for tr in [trend,'n' if trend=='c' else 'c']:
                for st in [stage,'screen']:
                    checks.append(Path(folder)/'results'/st/'tasks'/f'o{origin}_s{sid:02d}_w{win}_{tr}.json')
    for file in checks:
        if not file.exists():continue
        try: records=load(file)['fits']
        except (ValueError,KeyError):continue
        p,q=ORDERS[modelname]
        for record in records:
            if (record.get('p'),record.get('q'))==(p,q) and record.get('status')=='ok':
                seed_high_order(y,(p,q),trend,record)
                return


def reuse_screen_models(folder,jobs):
    import shutil
    from core import load,dump
    for _,stage,origin,sid,length,trend,names in jobs:
        key=f'o{origin}_s{sid:02d}_w{length}_{trend}'
        source=Path(folder)/'results'/'screen'/'tasks'/f'{key}.json'
        if not source.exists():continue
        target=Path(folder)/'results'/stage/'tasks'/f'{key}.json'
        current=load(target) if target.exists() else {'fits':[],'metrics':[]}
        prior=load(source)
        have={r['model'] for r in current['fits']}
        for record in prior['fits']:
            name=record['model']
            if name not in names or name in have:continue
            current['fits'].append(record)
            current['metrics'].extend([r for r in prior['metrics'] if r['model']==name])
            old=Path(folder)/'results'/'screen'/'predictions'/f'{key}_{name}.npz'
            new=Path(folder)/'results'/stage/'predictions'/old.name
            new.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(old,new)
            have.add(name)
        dump(target,current)


def training_diagnostics(result, y, order):
    if result is None:
        return {}
    p,q=order
    residual_result=result.model.filter(result.params,cov_type='none',
                                        conserve_memory=4+8+16+32+128+256)
    residuals=np.asarray(residual_result.resid).copy()
    residuals[~np.isfinite(y)]=np.nan
    residuals[:max(30,p+q+1)]=np.nan
    good=np.isfinite(residuals)
    edge=np.diff(np.r_[False,good,False].astype(int))
    starts,ends=np.flatnonzero(edge==1),np.flatnonzero(edge==-1)
    if not len(starts):
        return {}
    j=int(np.argmax(ends-starts))
    e=residuals[starts[j]:ends[j]]
    if len(e)<=100:
        return {}
    aa=acf(e,nlags=100,fft=True)
    n=len(e)
    quantities=n*(n+2)*np.cumsum(aa[1:]**2/(n-np.arange(1,101)))
    out={'training_residual_n':n,'residual_JB_pvalue':float(stats.jarque_bera(e).pvalue)}
    for lag in [30,40,60,100]:
        out[f'LB{lag}_pvalue']=float(stats.chi2.sf(quantities[lag-1],lag-p-q))
    out['LB_all_pass']=all(out[f'LB{k}_pvalue']>.05 for k in [30,40,60,100])
    return out
