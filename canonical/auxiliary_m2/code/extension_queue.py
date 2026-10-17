"""Only the authorized 12 M2 trajectories, six paired checks, then one formal test."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import stage_io as io

def event(kind, **fields):
    p=io.STAGE/'control/public_progress.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('ab') as f:f.write(io.encoded({'event':kind,'utc':io.now(),**fields}));f.flush();os.fsync(f.fileno())

def dispatch(command, name):
    folder=io.STAGE/'logs';folder.mkdir(exist_ok=True)
    with (folder/(name+'.log')).open('xb') as log:
        p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
        event('PROCESS_STARTED',name=name,pid=p.pid)
        code=p.wait()
    if code:raise RuntimeError(name+' failed with exit code '+str(code))

def main(anchor):
    m,anchor=io.manifest(anchor)
    if (io.STAGE/'RUN_STOP.json').exists():raise RuntimeError('Existing M2 STOP')
    if any(io.safe(j['output']).exists() for j in m['jobs']):raise RuntimeError('Existing M2 output; no overwrite or implicit restart')
    required=12*1_520_000_000+4_000_000_000
    if shutil.disk_usage(io.STAGE).free < required:raise RuntimeError('M2 needs '+str(required)+' free bytes')
    io.once(io.STAGE/'M2_EXECUTION_ATTEMPTED.json',{'manifest_sha256':anchor,'pid':os.getpid(),'utc':io.now(),'trajectories':12})
    count=0;gates=0
    try:
        for i,job in enumerate(m['jobs']):
            dispatch([sys.executable,str(io.STAGE/'code/extension_worker.py'),'--job-index',str(i),'--manifest-sha256',anchor],f'job_{i:02d}')
            complete=io.read(io.safe(job['output'])/'completion.json')
            if complete['optimizer_steps']!=1000 or complete['status']!='COMPLETE_REPLICATE_GATE_PENDING':raise ValueError('Incomplete M2 trajectory')
            count+=1;event('TRAJECTORY_COMPLETE',job=job,trajectories=count,pair_gates=gates)
            if job['replicate']=='replicate_2':
                dispatch([sys.executable,str(io.STAGE/'code/extension_pair_gate.py'),'--manifest-sha256',anchor,'--dataset',job['dataset'],'--seed',str(job['seed'])],f'pair_{job["dataset"]}_{job["seed"]}')
                report=io.read(io.safe(job['output']).parent/'reproducibility_report.json')
                if report['status']!='PASS':raise ValueError('M2 reproducibility failed')
                gates+=1;event('PAIR_GATE_PASS',dataset=job['dataset'],seed=job['seed'],trajectories=count,pair_gates=gates)
        io.once(io.STAGE/'control/training_complete.json',{'status':'PASS','method':'M2','trajectories':count,'pair_gates':gates,'manifest_sha256':anchor})
        event('ALL_M2_TRAINING_AND_REPRO_COMPLETE',trajectories=count,pair_gates=gates)
        dispatch([sys.executable,str(io.STAGE/'code/m2_formal_test.py'),'run','--stage',str(io.STAGE),'--contract',str(io.STAGE/'evaluation_contract.json')],'formal_test')
        io.once(io.STAGE/'control/complete.json',{'status':'M2_TRAINING_AND_FORMAL_TEST_COMPLETE','trajectories':count,'pair_gates':gates,'utc':io.now()})
        event('M2_COMPLETE',trajectories=count,pair_gates=gates)
    except Exception as exc:
        io.once(io.STAGE/'RUN_STOP.json',{'status':'STOPPED','type':type(exc).__name__,'message':str(exc),'trajectories':count,'pair_gates':gates,'utc':io.now()})
        event('FAILED',type=type(exc).__name__,message=str(exc),trajectories=count,pair_gates=gates)
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest-sha256',required=True);a=p.parse_args();main(a.manifest_sha256)
