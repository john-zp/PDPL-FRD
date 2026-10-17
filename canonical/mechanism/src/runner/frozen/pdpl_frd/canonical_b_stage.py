"""Only the approved mixed-pool B1/B2 grid; hidden truth is offline-only."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .canonical_runtime import file_sha256, json_bytes, verify_model_cache
from .canonical_a_stage import read_json, once

ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/'experiments/canonical_original_v1'
STAGE_ID='canonical_B_mixed_20260917'
STAGE=ROOT/'experiments'/STAGE_ID
RESULT=ROOT/'results'/STAGE_ID
JOBS=tuple((d,s) for d in ('amazon_cg_or','bfrd_bengali') for s in (42,2024,2025))
REPS=('replicate_1','replicate_2')
METHODS=('paper_spec_pdpl','ce_known_label_balanced')

def output_base(dataset,seed):
    if (dataset,seed) not in JOBS:raise ValueError('Outside the six authorized protocol B jobs')
    return RESULT/'B'/dataset/f'seed_{seed}'

def verify_runtime(expected_sha256,sources_only=False):
    path=STAGE/'runtime_manifest.json'
    if file_sha256(path)!=expected_sha256:raise ValueError('Frozen B runtime manifest mismatch')
    manifest=read_json(path)
    for e in manifest['source_files' if sources_only else 'files']:
        if '/offline_only/' in e['path'] or e['path'].startswith('data/'):
            raise ValueError('Raw or hidden-label data must not be in training package')
        if file_sha256(ROOT/e['path'])!=e['sha256']:raise ValueError('Frozen B file changed: '+e['path'])
    config=read_json(STAGE/'stage_config.json')
    if (config['stage']!=STAGE_ID or config['jobs']!=[{'dataset':d,'seed':s,'line':'B'} for d,s in JOBS]
        or config['methods']!=list(METHODS) or config['replicates']!=list(REPS)
        or config['training_runs']!=24 or config['test_export'] is not False
        or config['Revised_PDPL'] is not False or config['LLM'] is not False
        or config['hidden_truth_available_to_training'] is not False):raise ValueError('Unauthorized B design')
    registry=read_json(FROZEN/'protocol_registry.json')
    for key in ('common_config','paper_spec_math','evaluation','ce_known_label_balanced'):
        if config[key]!=registry[key]:raise ValueError('Frozen r2 definition changed: '+key)
    if config['protocol_B']!=registry['lines']['B']:raise ValueError('Frozen mixed-pool protocol changed')
    if (config['common_config']['epochs'],config['common_config']['optimizer_steps_per_epoch'],
        config['common_config']['total_optimizer_steps'])!=(5,200,1000):raise ValueError('Budget changed')
    return config,manifest

def verify_job_manifest(job_dir,expected_sha256,method=None,replicate=None):
    job_dir=Path(job_dir)
    if file_sha256(job_dir/'job_manifest.json')!=expected_sha256:raise ValueError('B job external anchor mismatch')
    manifest=read_json(job_dir/'job_manifest.json')
    if file_sha256(job_dir/'job_descriptor.json')!=manifest['job_descriptor_sha256']:raise ValueError('B descriptor changed')
    descriptor=read_json(job_dir/'job_descriptor.json')
    if (descriptor['dataset'],descriptor['seed']) not in JOBS or descriptor['line']!='B':raise ValueError('Invalid B job identity')
    if manifest['stage']!=STAGE_ID or manifest['dataset']!=descriptor['dataset'] or manifest['seed']!=descriptor['seed']:
        raise ValueError('B job identity binding mismatch')
    if method is not None and (method not in METHODS or replicate not in REPS):raise ValueError('Unauthorized B method/replicate')
    entries=(manifest['input_files'][method][replicate] if method is not None else
             [e for reps in manifest['input_files'].values() for values in reps.values() for e in values])
    for e in entries:
        if not e['path'].startswith('inputs/') or '..' in Path(e['path']).parts:raise ValueError('Invalid training view path')
        if file_sha256(job_dir/e['path'])!=e['sha256']:raise ValueError('B input changed: '+e['path'])
    return manifest,descriptor

def deduplicate_identical_checkpoint(pair):
    pair=Path(pair).resolve()
    if not pair.is_relative_to(RESULT.resolve()):raise ValueError('Checkpoint outside B stage')
    first,second=[pair/r/'best.pt' for r in REPS]
    a,b=file_sha256(first),file_sha256(second)
    record={'first_sha256':a,'second_sha256':b,'content_changed':False,'paths_preserved':True}
    if a==b:
        temporary=second.with_name('best.verified_hardlink.pt')
        if temporary.exists():raise ValueError('Unexpected checkpoint temporary')
        os.link(first,temporary);os.replace(temporary,second)
        if file_sha256(second)!=b:raise ValueError('Checkpoint storage bytes changed')
        record.update(operation='hardlink_byte_identical_completed_checkpoints',shared_inode=True,saved_bytes=first.stat().st_size)
    else:record.update(operation='none_file_bytes_differ',saved_bytes=0)
    once(pair/'storage_deduplication.json',record)

def child_run(snapshot,dataset,seed,method,rep,runtime_hash,job_dir,job_hash):
    if shutil.disk_usage(ROOT).free<5_000_000_000:raise RuntimeError('Insufficient disk; stop without changing training budget')
    pair=output_base(dataset,seed)/method
    cmd=[sys.executable,'-m','pdpl_frd.canonical_b_stage','replicate','--snapshot',str(snapshot),
         '--manifest-sha256',runtime_hash,'--dataset',dataset,'--seed',str(seed),'--method',method,
         '--replicate',rep,'--job-dir',str(job_dir),'--job-manifest-sha256',job_hash]
    print(f'START B/{dataset}/{seed}/{method}/{rep}',flush=True)
    with (pair/(rep+'.log')).open('x',encoding='utf-8') as log:
        process=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in process.stdout:print(line,end='',flush=True);log.write(line);log.flush()
        if process.wait()!=0:raise RuntimeError('Training failed; stop without retry: '+str(pair/rep))

def seal_training(runtime_hash):
    """No hidden truth is read here; seal all completed training before diagnostics."""
    files=[{'path':p.relative_to(RESULT).as_posix(),'sha256':file_sha256(p),'bytes':p.stat().st_size}
           for p in sorted(RESULT.rglob('*')) if p.is_file()]
    if any('offline' in e['path'] or 'mining_diagnostics' in e['path'] for e in files):
        raise ValueError('Diagnostics existed before whole-grid training seal')
    once(RESULT/'training_evidence_seal.json',{'status':'COMPLETE_TRAINING_SEALED','training_runs':24,
         'pair_gates_passed':12,'runtime_manifest_sha256':runtime_hash,'files':files,
         'test_exported':False,'sealed_at_utc':datetime.now(timezone.utc).isoformat()})

def run_stage(snapshot,runtime_hash):
    from .canonical_b_gates import compare_b2_pair,compare_b1_pair
    config,_=verify_runtime(runtime_hash)
    verify_model_cache(snapshot,config['official_model_manifest'],config['common_config'])
    for d,s in JOBS:
        job=STAGE/'jobs'/d/f'seed_{s}'
        verify_job_manifest(job,config['job_manifest_sha256'][d+'/'+str(s)])
        if (job/'offline_only').exists():raise ValueError('Hidden truth must be absent from the training server project')
    RESULT.mkdir(parents=True,exist_ok=False)
    once(RESULT/'stage_start.json',{'runtime_manifest_sha256':runtime_hash,'jobs':config['jobs'],'runs':24,
         'test_exported':False,'hidden_truth_available_to_training':False,'started_at_utc':datetime.now(timezone.utc).isoformat()})
    completed=0
    try:
        for dataset,seed in JOBS:
            base=output_base(dataset,seed);job=STAGE/'jobs'/dataset/f'seed_{seed}'
            job_hash=config['job_manifest_sha256'][dataset+'/'+str(seed)]
            once(base/'job_input_anchor.json',{'job_manifest_sha256':job_hash,
                 'job_descriptor_sha256':file_sha256(job/'job_descriptor.json'),'runtime_manifest_sha256':runtime_hash})
            for method in METHODS:
                pair=base/method;pair.mkdir(parents=True)
                for rep in REPS:
                    child_run(snapshot,dataset,seed,method,rep,runtime_hash,job,job_hash);completed+=1
                gate_fn=compare_b2_pair if method=='paper_spec_pdpl' else compare_b1_pair
                gate=gate_fn(pair,dataset,seed,runtime_hash,job,job_hash)
                if gate['status']!='PASS':raise RuntimeError(method+' reproducibility gate FAIL; stop without retry or next configuration')
                deduplicate_identical_checkpoint(pair)
            once(base/'configuration_completion.json',{'dataset':dataset,'seed':seed,'line':'B','status':'PASS',
                 'training_runs':4,'test_exported':False,'runtime_manifest_sha256':runtime_hash,'job_manifest_sha256':job_hash})
            print(f'COMPLETE B/{dataset}/{seed}: both full duplicate gates PASS',flush=True)
        verify_runtime(runtime_hash)
        seal_training(runtime_hash)
        once(RESULT/'stage_completion.json',{'status':'COMPLETE_STOPPED','training_runs':completed,'test_exported':False,
             'action':'REPORT_B_VALIDATION_AND_OFFLINE_DIAGNOSTICS_THEN_WAIT_FOR_HUMAN',
             'training_evidence_seal_sha256':file_sha256(RESULT/'training_evidence_seal.json'),
             'finished_at_utc':datetime.now(timezone.utc).isoformat()})
        print('All 24 B training runs sealed. STOP training; offline diagnostics only.',flush=True)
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
        print('B frozen source/config/views verified; no training in preflight.');return
    output_base(args.dataset,args.seed)
    if not args.job_dir or not args.job_manifest_sha256:raise ValueError('B sealed job is required')
    if file_sha256(args.job_dir/'job_manifest.json')!=args.job_manifest_sha256:raise ValueError('Job seal mismatch')
    bootstrap=read_json(args.job_dir/'job_manifest.json')
    if file_sha256(args.job_dir/'job_descriptor.json')!=bootstrap['job_descriptor_sha256']:raise ValueError('Descriptor mismatch')
    descriptor=read_json(args.job_dir/'job_descriptor.json')
    if (descriptor['dataset'],descriptor['seed'],descriptor['line'])!=(args.dataset,args.seed,'B'):
        raise ValueError('CLI and sealed B identity mismatch')
    # Each worker installs its data allowlist before verifying method-specific input views.
    if args.method=='paper_spec_pdpl':
        from .canonical_b_pdpl import run_one
        run_one(args.snapshot,output_base(args.dataset,args.seed)/args.method,args.replicate,args.dataset,args.seed,
                {'stage':STAGE_ID,'runtime_manifest_sha256':args.manifest_sha256},args.job_dir,args.job_manifest_sha256)
    else:
        from .canonical_b_ce import run_one
        run_one(args.snapshot,args.job_dir,args.replicate,args.job_manifest_sha256,args.manifest_sha256)

if __name__=='__main__':main()
