import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import time
import traceback
import json
from core import (dump,load,prepare_cache,candidate_job,SCREEN_ORIGINS,TUNE_ORIGINS,ORDERS)


def run_jobs(folder,stage,jobs,worker,workers):
    start=time.time();done=[];failed=[]
    print(f'{stage}: {len(jobs)} tasks; workers={workers}',flush=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures={executor.submit(worker,j):j for j in jobs}
        for future in as_completed(futures):
            try:
                result=future.result();done.append(result)
                if len(done)%10==0 or len(done)==len(jobs):
                    print(f'{stage} {len(done)}/{len(jobs)} elapsed={time.time()-start:.1f}s last={result}',flush=True)
            except Exception as exc:
                fail={'job':str(futures[future]),'error':str(exc),'traceback':traceback.format_exc()};failed.append(fail)
                print('FAILED',json.dumps(fail),flush=True)
            dump(folder/f'progress_{stage}.json',{'status':'running','completed':len(done),'total':len(jobs),
                'elapsed_seconds':time.time()-start,'failures':failed})
    dump(folder/f'progress_{stage}.json',{'status':'complete' if not failed else 'failed','completed':len(done),
        'total':len(jobs),'elapsed_seconds':time.time()-start,'failures':failed})
    if failed:raise RuntimeError(f'{stage}: {len(failed)} failed tasks')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['screen','tune','freeze','diagnostics','final','reports','audit'])
    p.add_argument('--root',required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();root=Path(a.root).resolve();folder=Path(__file__).resolve().parents[1]
    for n in ['results','cache','figures','logs']:(folder/n).mkdir(exist_ok=True,parents=True)
    if a.stage=='screen':
        dump(folder/'experiment_plan.json',{
            'development':[0,1529],'sealed_test':[1530,1698], 'screen_origins':SCREEN_ORIGINS,
            'structure_validation_origins':TUNE_ORIGINS,'days_per_origin':5,'symbols':list(range(39)),
            'screen_windows':[10,20,60],'screen_trends':['c','n'],'screen_models':['ARMA11','MA20'],
            'structure_candidates':ORDERS,'optimizer':'low-order original Gaussian ML; high-order exact profiled Gaussian ML with checked Kalman likelihood',
            'delayed_rule':'date d target labels not used before all date d predictions; previous dates allowed',
            'immediate_rule':'causal one-step prior, previous current-date targets allowed, no smoothing',
            'parameter_refit_days':5,'bootstrap':'paired moving date blocks length10, 1000 replicates',
            'prediction_adjustment_grid':{'state_alpha':[0,.25,.5,1],'mean_beta':[0,.5,1]},
            'selection':'screen window/trend jointly with ARMA11 and MA20 globally per regime; order per asset; adjustment globally; development selection only',
            'evaluation_status':'retrospective common re-evaluation; final dates previously inspected in earlier studies',
            'interval_calibration':'per-asset within-day-band 95th absolute development error, descriptive empirical interval, no formal conformal guarantee',
            'final_comparators':['Zero','TrainingMean','PreviousDaySameTime','LastPublishedValue','Phase1_ARMA11',
                'Delayed_Selected','Delayed_Adjusted','Immediate_SameModel','Immediate_Selected','ImmediatePersistence'],
            'final_no_tuning':True})
        print('Preparing development cache without reading final partition',flush=True)
        print(prepare_cache(root,folder,'development'),flush=True)
        jobs=[(str(folder),'screen',o,s,w,t,['ARMA11','MA20']) for o in SCREEN_ORIGINS for s in range(39) for w in [10,20,60] for t in ['c','n']]
        run_jobs(folder,'screen',jobs,candidate_job,a.workers)
        from analysis_stage import screen_summary
        screen_summary(folder)
    elif a.stage=='tune':
        from analysis_stage import tuning_jobs,tune_summary
        run_jobs(folder,'tune',tuning_jobs(folder),candidate_job,a.workers);tune_summary(folder)
    elif a.stage=='freeze':
        from analysis_stage import freeze_protocol
        freeze_protocol(folder)
    elif a.stage=='diagnostics':
        from diagnostics_stage import diagnostics_job,combine_diagnostics
        jobs=[(str(folder),s) for s in range(39)]
        run_jobs(folder,'diagnostics',jobs,diagnostics_job,a.workers);combine_diagnostics(folder)
    elif a.stage=='final':
        from final_stage import final_job,final_summary
        print('Protocol frozen; preparing final cache',flush=True);print(prepare_cache(root,folder,'final'),flush=True)
        jobs=[(str(folder),o,s,min(5,1699-o)) for o in range(1530,1699,5) for s in range(39)]
        run_jobs(folder,'final',jobs,final_job,a.workers);final_summary(folder)
    elif a.stage=='reports':
        from report_stage import reports
        reports(folder,root)
    elif a.stage=='audit':
        from audit_stage import audit
        audit(folder,root)


if __name__=='__main__':main()
