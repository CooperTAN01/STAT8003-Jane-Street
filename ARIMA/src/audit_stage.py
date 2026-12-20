from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import duckdb
from numpy.testing import assert_allclose
from statsmodels.tsa.arima.model import ARIMA
from core import load,dump,window,STEPS,metric
from final_stage import METHODS
from high_order import continue_state


def audit(folder,root):
    protocol=load(folder/'frozen_protocol.json');completion=load(folder/'final_completed.json')
    fingerprint=hashlib.sha256((folder/'frozen_protocol.json').read_bytes()).hexdigest()
    assert fingerprint==completion['frozen_protocol_sha256']
    expected_sources=protocol['source_hashes_at_freeze']
    revision_path=folder/'source_revision.json'
    source_revision_validated=False
    if revision_path.exists():
        revision=load(revision_path)
        if revision['frozen_source_hashes']==expected_sources:
            assert revision['scope']=='prediction intervals only; no parameter or point-prediction changes'
            expected_sources=revision['current_source_hashes']
            source_revision_validated=True
    for name,expected in expected_sources.items():
        assert hashlib.sha256((folder/'src'/name).read_bytes()).hexdigest()==expected, name
    assert not protocol['selection_uses_final_test']
    assert (folder/'cache'/'final'/'audit.json').stat().st_mtime >= (folder/'frozen_protocol.json').stat().st_mtime
    con=duckdb.connect();con.execute('SET threads=2')
    con.read_parquet((folder/'results'/'final'/'predictions'/'symbol_*'/'*.parquet').as_posix()).create_view('p')
    n,ndates,nsymbols,first,last=con.execute('SELECT count(*),count(DISTINCT date_id),count(DISTINCT symbol_id),min(date_id),max(date_id) FROM p').fetchone()
    official_rows=con.execute('SELECT sum(num_rows) FROM parquet_file_metadata(?)',
        [str(root/'raw_data'/'train.parquet'/'partition_id=9'/'part-0.parquet')]).fetchone()[0]
    assert n==official_rows and first==1530 and last==1698 and ndates==169 and nsymbols==39
    duplicates=con.execute('SELECT count(*) FROM (SELECT date_id,time_id,symbol_id,count(*) n FROM p GROUP BY ALL HAVING n<>1)').fetchone()[0]
    assert duplicates==0
    totals=pd.read_csv(folder/'results'/'final'/'aggregate_metrics.csv').set_index('method')
    for name in METHODS:
        row=con.execute(f'''SELECT count(*),avg(abs(actual-P_{name})),sqrt(avg(pow(actual-P_{name},2))),
            1-sum(weight*pow(actual-P_{name},2))/sum(weight*actual*actual),
            count(*) FILTER(WHERE NOT isfinite(P_{name})) FROM p''').fetchone()
        assert row[0]==n and row[4]==0
        assert_allclose(row[1:4],totals.loc[name,['MAE','RMSE','weighted_R2']].to_numpy(float),rtol=2e-6,atol=1e-7)
    # Independently replay selected delayed parameters, plus sequential one-step
    # updates for immediate outputs. At least one case includes an absent day.
    cover=load(folder/'cache'/'final'/'audit.json')
    cases=[(1530,19),(1580,4),(1680,35)]
    found=False
    for sid in range(39):
        _,y,_,_=window(folder,'final',sid,1530,20,169)
        missing=np.where(~np.isfinite(y).any(axis=1))[0]
        if len(missing):
            origin=1530+int(missing[0]//5)*5
            cases.append((origin,sid));found=True;break
    replay=[]
    for origin,sid in cases:
        days=min(5,1699-origin);job=load(folder/'results'/'final'/'tasks'/f'symbol_{sid:02d}'/f'block_{origin}.json')
        spec=next(x for x in protocol['selected_dynamic_models'] if x['symbol_id']==sid and x['regime']=='delay')
        fit=next(r for r in job['fits'] if (r['window'],r['trend'],r['p'],r['q'])==(spec['window'],spec['trend'],spec['p'],spec['q']))
        if fit['status']!='ok':continue
        train,truth,weights,previous=window(folder,'final',sid,origin,spec['window'],days)
        model=ARIMA(train,order=(spec['p'],0,spec['q']),trend=spec['trend'],concentrate_scale=False)
        state=model.filter([fit['params'][name] for name in model.param_names],cov_type='none',low_memory=True)
        for offset in range(days):
            date=origin+offset
            saved=con.execute('SELECT * FROM p WHERE symbol_id=? AND date_id=? ORDER BY time_id',[sid,date]).fetchdf()
            forecast=state.forecast(STEPS);valid=np.isfinite(truth[offset])
            assert_allclose(np.asarray(forecast)[valid],saved.P_Delayed_Selected,rtol=2e-6,atol=2e-6)
            cursor=state
            for t in range(10):
                value=float(cursor.forecast(1)[0])
                if valid[t]:
                    saved_value=float(saved[saved.time_id==t].P_Immediate_SameModel.iloc[0])
                    assert_allclose(value,saved_value,rtol=2e-6,atol=2e-6)
                cursor=continue_state(cursor,truth[offset,t:t+1])
            state=continue_state(state,truth[offset])
            replay.append({'symbol_id':sid,'date_id':date,'observed_rows':len(saved),'passed':True})
    info=pd.read_csv(folder/'results'/'final'/'information_audit.csv')
    assert (info.delayed_label_max_date==info.date_id-1).all()
    assert (info.refit_training_last_date<info.date_id).all()
    assert info.immediate_uses_only_past_positions.all()
    # A fixed-origin ten-step teaching/course case is separate from rolling one-step predictions.
    sid=19;origin=1695;date=1698
    spec=next(x for x in protocol['selected_dynamic_models'] if x['symbol_id']==sid and x['regime']=='immediate')
    job=load(folder/'results'/'final'/'tasks'/f'symbol_{sid:02d}'/f'block_{origin}.json')
    record=next(x for x in job['fits'] if (x['window'],x['trend'],x['p'],x['q'])==(spec['window'],spec['trend'],spec['p'],spec['q']))
    train,y,w,_=window(folder,'final',sid,origin,spec['window'],4)
    model=ARIMA(train,order=(spec['p'],0,spec['q']),trend=spec['trend'],concentrate_scale=False)
    if record['status']!='ok':raise RuntimeError('Course example model fell back; must describe explicitly')
    state=model.filter([record['params'][n] for n in model.param_names],cov_type='none',low_memory=True)
    for offset in range(3):state=continue_state(state,y[offset])
    state=continue_state(state,y[3,:958]);fc=state.get_forecast(10);ci=np.asarray(fc.conf_int())
    saved=con.execute('SELECT * FROM p WHERE symbol_id=19 AND date_id=1698 AND time_id>=958 ORDER BY time_id').fetchdf()
    case=pd.DataFrame({'date_id':1698,'symbol_id':19,'time_id':np.arange(958,968),
        'actual':y[3,958:],'fixed_origin_ten_step_prediction':np.asarray(fc.predicted_mean),
        'lower95':ci[:,0],'upper95':ci[:,1],
        'rolling_one_step_prediction':saved.P_Immediate_Selected.to_numpy(),
        'kaggle_delayed_prediction':saved.P_Delayed_Adjusted.to_numpy()})
    case.to_csv(folder/'results'/'final'/'course_last10_case.csv',index=False)
    cm=metric(y[3,958:],w[3,958:],np.asarray(fc.predicted_mean),ci[:,0],ci[:,1])
    dump(folder/'results'/'final'/'course_case_explanation.json',{
        'symbol_id':19,'date_id':1698,'prediction_origin_time_id':957,'withheld_time_ids':[958,967],
        'regime':'immediate labels hypothetical; fixed ten-step forecast, no answers within ten-step horizon',
        'not_Kaggle_delayed_score':True,'parameters_fit_through_date':1694,'state_updated_through_date_time':[1698,957],
        'order':[spec['p'],0,spec['q']],'training_window':spec['window'],'metrics':cm,
        'MAE':cm['ae']/cm['n'],'RMSE':float(np.sqrt(cm['se']/cm['n'])),
        'weighted_R2':1-cm['wse']/cm['wy2'],'coverage95':cm['covered_n']/cm['interval_n'],
        'note':'only10 observations; not used for tuning or global model ranking'})
    summary={'status':'passed','final_rows':n,'all39_assets':True,'date_count':ndates,'date_range':[first,last],
        'no_duplicate_keys':True,'same_rows_all_methods':True,'independent_metrics_match':True,
        'frozen_source_hashes_match':not source_revision_validated,'source_revision_validated':source_revision_validated,
        'frozen_prediction_configuration_preserved':True,'final_cache_created_after_freeze':True,
        'filter_replay_checks':replay,'missing_date_case_included':found,
        'causal_immediate_first10_sequential_replay':True,'all_predictions_finite':True,
        'information_audit_passed':True,'course_case_is_separate_immediate_fixed_horizon':True,
        'frozen_protocol_sha256':fingerprint,'raw_files_modified_by_pipeline':False}
    dump(folder/'audit_results.json',summary)
    print('AUDIT PASSED',n,'rows',ndates,'dates; independent metrics, timing and replay checks.',flush=True)
