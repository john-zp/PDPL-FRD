"""Exact authorized remaining protocol-A queue; no test or tuning dispatch."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .canonical_runtime import file_sha256, json_bytes, write_json, verify_model_cache

ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/'experiments/canonical_original_v1'
STAGE=ROOT/'experiments/canonical_A_remaining_20260917'
STAGE_ID='canonical_A_remaining_20260917'
RESULT=ROOT/'results/canonical_A_remaining_20260917'
JOBS=(('amazon_cg_or',2024),('amazon_cg_or',2025),('bfrd_bengali',42),('bfrd_bengali',2024),('bfrd_bengali',2025))
REPS=('replicate_1','replicate_2')
METHODS=('paper_spec_pdpl','ce_known_label_balanced','ce_replay')

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def output_base(dataset,seed):
    if (dataset,seed) not in JOBS:raise ValueError('Outside the five authorized remaining A configurations')
    return RESULT/'A'/dataset/f'seed_{seed}'
def once(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write(json_bytes(value))

def verify_runtime(expected_sha256,sources_only=False):
    path=STAGE/'runtime_manifest.json'
    if file_sha256(path)!=expected_sha256:raise ValueError('Frozen remaining-A manifest mismatch')
    manifest=read_json(path)
    for e in manifest['source_files' if sources_only else 'files']:
        if file_sha256(ROOT/e['path'])!=e['sha256']:raise ValueError('Frozen file mismatch: '+e['path'])
    config=read_json(STAGE/'stage_config.json')
    if (config['stage']!=STAGE_ID or config['jobs']!=[{'dataset':d,'seed':s,'line':'A'} for d,s in JOBS]
        or config['methods']!=list(METHODS) or config['replicates']!=list(REPS)
        or config['new_training_runs']!=30 or config['test_export'] is not False
        or config['Revised_PDPL'] is not False or config['LLM'] is not False):
        raise ValueError('Unauthorized remaining-A design')
    registry=read_json(FROZEN/'protocol_registry.json')
    for key in ('common_config','paper_spec_math','evaluation'):
        if config[key]!=registry[key]:raise ValueError('Frozen r2 definition mismatch: '+key)
    if (config['common_config']['epochs'],config['common_config']['optimizer_steps_per_epoch'],
        config['common_config']['total_optimizer_steps'])!=(5,200,1000):raise ValueError('Budget changed')
    if not sources_only:
        parity=read_json(STAGE/'cross_environment_parity_report.json')
        if (file_sha256(STAGE/'cross_environment_parity_report.json')!=config['parity_report_sha256']
            or parity['status']!='PASS' or parity['max_abs_validation_logit_diff']!=0
            or not parity['checks'] or not all(c['passed'] for c in parity['checks'])
            or parity['reference_seal_sha256']!='21e06222b46e3c5b0b49af1ae7016a929d179d9b073052ec1235881e68c9a3a4'
            or parity['test_exported'] is not False):raise ValueError('Cross-environment parity gate not satisfied')
    return config,manifest

def verify_job_manifest(job_dir,expected_sha256,method=None,replicate=None):
    job_dir=Path(job_dir)
    if file_sha256(job_dir/'job_manifest.json')!=expected_sha256:raise ValueError('Job manifest external anchor mismatch')
    manifest=read_json(job_dir/'job_manifest.json')
    if file_sha256(job_dir/'job_descriptor.json')!=manifest['job_descriptor_sha256']:raise ValueError('Job descriptor changed')
    descriptor=read_json(job_dir/'job_descriptor.json')
    if (descriptor['dataset'],descriptor['seed']) not in JOBS or descriptor['line']!='A':raise ValueError('Invalid job identity')
    if descriptor['source_runtime_manifest_sha256']!=manifest['runtime_manifest_sha256']:raise ValueError('Job runtime mismatch')
    entries=(manifest['input_files'][method][replicate] if method is not None else
             [e for reps in manifest['input_files'].values() for values in reps.values() for e in values])
    for e in entries:
        if file_sha256(job_dir/e['path'])!=e['sha256']:raise ValueError('Job input changed: '+e['path'])
    return manifest,descriptor

def deduplicate_identical_checkpoint(pair):
    """Preserve both completed paths and bytes while sharing identical storage."""
    pair=Path(pair).resolve()
    if not pair.is_relative_to(RESULT.resolve()):raise ValueError('Checkpoint outside this new stage')
    first,second=[pair/r/'best.pt' for r in REPS]
    a,b=file_sha256(first),file_sha256(second)
    record={'first_sha256':a,'second_sha256':b,'content_changed':False,'paths_preserved':True}
    if a==b:
        temporary=second.with_name('best.verified_hardlink.pt')
        if temporary.exists():raise ValueError('Unexpected dedup temporary')
        os.link(first,temporary)
        os.replace(temporary,second)
        if file_sha256(second)!=b:raise ValueError('Checkpoint bytes changed during storage dedup')
        record.update({'operation':'hardlink_byte_identical_completed_checkpoints','shared_inode':True,'saved_bytes':first.stat().st_size})
    else:record.update({'operation':'none_file_bytes_differ','saved_bytes':0})
    once(pair/'storage_deduplication.json',record)

def seal_a3(pair,runtime_hash):
    pair=Path(pair);gate=read_json(pair/'reproducibility_report.json')
    if gate['status']!='PASS' or not all(c['passed'] for c in gate['checks']):raise ValueError('A3 gate not passed')
    files=[{'path':str(p.relative_to(pair)).replace('\\','/'),'sha256':file_sha256(p),'bytes':p.stat().st_size}
           for p in sorted(pair.rglob('*')) if p.is_file()]
    seal={'gate_status':'PASS','test_exported':False,'gate_report_sha256':file_sha256(pair/'reproducibility_report.json'),
          'runtime_manifest_sha256':runtime_hash,'files':files,'sealed_at_utc':datetime.now(timezone.utc).isoformat()}
    path=pair/'completed_a3_evidence_seal.json';once(path,seal)
    return path

def prepare_job(dataset,seed,a3_pair,seal_path,runtime_hash):
    from .canonical_a_data import prepare_inputs,input_relative_paths
    job_dir=STAGE/'jobs'/dataset/f'seed_{seed}'
    if job_dir.exists():raise ValueError('Job preparation already exists; no overwrite/reselection')
    mask_path=FROZEN/'masks/A'/dataset/f'seed_{seed}.json'
    mask=read_json(mask_path);init=read_json(a3_pair/'replicate_1/initialization.json')
    descriptor={'dataset':dataset,'seed':seed,'line':'A','mask_sha256':mask['mask_sha256'],
                'mask_path':str(mask_path.relative_to(ROOT)).replace('\\','/'),
                'shared_initialization_sha256':init['shared_path_sha256'],
                'completed_A3_evidence_seal_sha256':file_sha256(seal_path),
                'source_runtime_manifest_sha256':runtime_hash,'source_stage':STAGE_ID}
    once(job_dir/'job_descriptor.json',descriptor)
    prepare_inputs(ROOT,job_dir,dataset,seed,a3_pair,seal_path,STAGE/'runtime_manifest.json')
    inputs={method:{rep:[{'path':name,'sha256':file_sha256(job_dir/name),'bytes':(job_dir/name).stat().st_size}
                        for name in input_relative_paths(method,rep)] for rep in REPS} for method in METHODS[1:]}
    once(job_dir/'job_manifest.json',{'dataset':dataset,'seed':seed,'line':'A','runtime_manifest_sha256':runtime_hash,
         'job_descriptor_sha256':file_sha256(job_dir/'job_descriptor.json'),'input_files':inputs})
    digest=file_sha256(job_dir/'job_manifest.json')
    verify_job_manifest(job_dir,digest)
    once(output_base(dataset,seed)/'job_input_anchor.json',{'job_manifest_sha256':digest,
         'job_descriptor_sha256':file_sha256(job_dir/'job_descriptor.json'),'completed_A3_evidence_seal_sha256':file_sha256(seal_path)})
    return job_dir,digest

def child_run(snapshot,dataset,seed,method,rep,runtime_hash,job_dir=None,job_hash=None):
    if shutil.disk_usage(ROOT).free<5_000_000_000:raise RuntimeError('Insufficient free disk; stop before training, no budget change')
    pair=output_base(dataset,seed)/method
    cmd=[sys.executable,'-m','pdpl_frd.canonical_a_stage','replicate','--snapshot',str(snapshot),
         '--manifest-sha256',runtime_hash,'--dataset',dataset,'--seed',str(seed),'--method',method,'--replicate',rep]
    if job_dir:cmd += ['--job-dir',str(job_dir),'--job-manifest-sha256',job_hash]
    print(f'START {dataset}/{seed}/{method}/{rep}',flush=True)
    with (pair/(rep+'.log')).open('x',encoding='utf-8') as log:
        process=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in process.stdout:print(line,end='',flush=True);log.write(line);log.flush()
        if process.wait()!=0:raise RuntimeError('Training failed; stop without retry: '+str(pair/rep))

def run_stage(snapshot,runtime_hash):
    from .canonical_a_gates import compare_a3_pair,compare_ce_pair
    config,_=verify_runtime(runtime_hash)
    verify_model_cache(snapshot,config['official_model_manifest'],config['common_config'])
    RESULT.mkdir(parents=True,exist_ok=False)
    once(RESULT/'stage_start.json',{'runtime_manifest_sha256':runtime_hash,'parity_report_sha256':config['parity_report_sha256'],
         'jobs':config['jobs'],'runs':30,'test_exported':False,'started_at_utc':datetime.now(timezone.utc).isoformat()})
    completed=0
    try:
        for dataset,seed in JOBS:
            base=output_base(dataset,seed);pair=base/METHODS[0];pair.mkdir(parents=True)
            for rep in REPS:
                child_run(snapshot,dataset,seed,METHODS[0],rep,runtime_hash);completed+=1
            gate=compare_a3_pair(pair,dataset,seed,runtime_hash)
            if gate['status']!='PASS':raise RuntimeError('A3 reproducibility gate FAIL; no CE or next configuration')
            deduplicate_identical_checkpoint(pair)
            seal_path=seal_a3(pair,runtime_hash)
            job_dir,job_hash=prepare_job(dataset,seed,pair,seal_path,runtime_hash)
            for method in METHODS[1:]:
                pair=base/method;pair.mkdir()
                for rep in REPS:
                    child_run(snapshot,dataset,seed,method,rep,runtime_hash,job_dir,job_hash);completed+=1
                gate=compare_ce_pair(pair,method,dataset,seed,job_dir,job_hash)
                if gate['status']!='PASS':raise RuntimeError(method+' reproducibility gate FAIL; stop')
                deduplicate_identical_checkpoint(pair)
            once(base/'configuration_completion.json',{'dataset':dataset,'seed':seed,'line':'A','status':'PASS',
                 'training_runs':6,'test_exported':False,'runtime_manifest_sha256':runtime_hash,'job_manifest_sha256':job_hash})
            print(f'COMPLETE {dataset}/{seed}: all three duplicate gates PASS',flush=True)
        verify_runtime(runtime_hash)
        once(RESULT/'stage_completion.json',{'status':'COMPLETE_STOPPED','training_runs':completed,'test_exported':False,
             'action':'REPORT_ALL_A_VALIDATION_THEN_WAIT_FOR_HUMAN','finished_at_utc':datetime.now(timezone.utc).isoformat()})
        print('Remaining A complete; no test/B/Revised/LLM queue. STOP.',flush=True)
    except Exception as exc:
        once(RESULT/'stage_failure.json',{'status':'STOPPED','completed_runs':completed,'error':str(exc),
             'action':'NO_RETRY_NO_OTHER_CONFIGURATIONS','test_exported':False})
        raise

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['stage','replicate','preflight'])
    p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--manifest-sha256',required=True)
    p.add_argument('--dataset');p.add_argument('--seed',type=int);p.add_argument('--method',choices=METHODS)
    p.add_argument('--replicate',choices=REPS);p.add_argument('--job-dir',type=Path);p.add_argument('--job-manifest-sha256')
    args=p.parse_args()
    if args.action=='stage':return run_stage(args.snapshot,args.manifest_sha256)
    if args.action=='preflight':
        config,_=verify_runtime(args.manifest_sha256)
        verify_model_cache(args.snapshot,config['official_model_manifest'],config['common_config'])
        print('Frozen files, approved five jobs and exact cross-environment parity verified; no training in preflight.')
        return
    output_base(args.dataset,args.seed)
    if args.method==METHODS[0]:
        from .canonical_a_a3 import run_one
        verify_runtime(args.manifest_sha256)
        run_one(args.snapshot,output_base(args.dataset,args.seed)/args.method,args.replicate,args.dataset,args.seed,
                {'stage':STAGE_ID,'runtime_manifest_sha256':args.manifest_sha256})
    else:
        from .canonical_a_ce import run_one
        if not args.job_dir or not args.job_manifest_sha256:raise ValueError('Sealed CE job required')
        if file_sha256(args.job_dir/'job_manifest.json')!=args.job_manifest_sha256:raise ValueError('CE job seal mismatch')
        bootstrap=read_json(args.job_dir/'job_manifest.json')
        if file_sha256(args.job_dir/'job_descriptor.json')!=bootstrap['job_descriptor_sha256']:raise ValueError('CE descriptor mismatch')
        descriptor=read_json(args.job_dir/'job_descriptor.json')
        if (descriptor['dataset'],descriptor['seed'])!=(args.dataset,args.seed):raise ValueError('CLI and sealed CE job identity mismatch')
        if bootstrap['runtime_manifest_sha256']!=args.manifest_sha256:raise ValueError('CLI and sealed CE runtime mismatch')
        # The CE worker enforces its own file allowlist before reading data.
        run_one(args.snapshot,args.job_dir,args.method,args.replicate,args.job_manifest_sha256)

if __name__=='__main__':main()
