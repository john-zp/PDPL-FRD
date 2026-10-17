"""Dataset-scope wrapper around unchanged historical M3 reproducibility checks."""
import argparse
from pathlib import Path
import stage_io as io

def compare_pair(m, dataset, seed):
    import determinism_gate as frozen
    if dataset not in io.DATASETS or seed not in (42,2024,2025): raise ValueError('Outside M3 extension scope')
    jobs = [j for j in m['jobs'] if (j['dataset'],j['seed'],j['method']) == (dataset,seed,'M3')]
    jobs.sort(key=lambda j:j['replicate'])
    if len(jobs)!=2 or [j['replicate'] for j in jobs]!=['replicate_1','replicate_2']: raise ValueError('Replicate scope invalid')
    pair = io.safe(jobs[0]['output']).parent
    if (pair/'reproducibility_report.json').exists(): raise FileExistsError('Reproducibility result already exists')
    prepared=m['prepared'][dataset]
    train=io.read(io.safe(prepared['train_views'][str(seed)])); valid=io.read(io.safe(prepared['validation_view']))
    mask=io.read(io.safe(prepared['masks'][str(seed)]))
    checks=[]; maximum=None; error=None
    check=lambda name,passed:checks.append({'check':name,'passed':bool(passed)})
    try:
        records=[frozen._replicate(io.STAGE,m,j,train,valid,mask,check,io.sha(io.STAGE/'llm_training_grid_manifest.json')) for j in jobs]
        maximum=frozen._equal_pair(records,check)
        check('pair:maximum_validation_logit_difference_zero',maximum==0.)
    except Exception as exc:
        error={'type':type(exc).__name__,'message':str(exc)};check('gate_exception',False)
    result={'status':'PASS' if checks and all(c['passed'] for c in checks) and error is None else 'FAIL',
            'dataset':dataset,'seed':seed,'method':'M3','replicates':['replicate_1','replicate_2'],
            'expected_steps_per_replicate':1000,'checks':checks,'check_count':len(checks),
            'max_abs_validation_logit_diff':maximum,'error':error,'test_exported':False,
            'replicate_selection':'replicate_1_prespecified','replicate_2_role':'determinism_only'}
    io.once(pair/'reproducibility_report.json',result)
    if result['status']=='PASS':
        for j in jobs: io.seal(io.safe(j['output']))
        io.seal(pair)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest-sha256',required=True);p.add_argument('--dataset',required=True);p.add_argument('--seed',type=int,required=True)
    a=p.parse_args();m,_=io.manifest(a.manifest_sha256);r=compare_pair(m,a.dataset,a.seed)
    print(io.encoded({'status':r['status'],'dataset':a.dataset,'seed':a.seed}).decode().strip(),flush=True)
    if r['status']!='PASS': raise SystemExit(2)
