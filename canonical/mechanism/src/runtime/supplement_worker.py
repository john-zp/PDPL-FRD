"""Isolated supplementary worker; existing scientific engines remain unchanged."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
ABLATIONS = ('no_mining', 'no_disentanglement', 'no_preference_loss', 'no_reward_calibration')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_bytes())

def put(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        f.write((json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)+'\n').encode()); f.flush(); os.fsync(f.fileno())

def safe(relative):
    p = (ROOT / relative).resolve()
    if not p.is_relative_to(ROOT) or Path(relative).is_absolute(): raise ValueError('Scope escape')
    return p

def checked(entry):
    p = safe(entry['path'])
    if sha(p) != entry['sha256'] or ('bytes' in entry and p.stat().st_size != entry['bytes']):
        raise ValueError('Bound file changed: '+entry['path'])
    return p.read_bytes()

def imports():
    for path in (ROOT/'src/runner/frozen', ROOT/'src/engines', ROOT/'src/runtime'):
        sys.path.insert(0, str(path))
    for k,v in {'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
                'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
                'CUBLAS_WORKSPACE_CONFIG':':4096:8'}.items(): os.environ[k]=v

def load_ablation_data(binding):
    from pdpl_frd.canonical_data import ObservedDataset, canonical_bytes
    files = binding['files']
    rows = [json.loads(x) for x in checked(files['observed_train']).splitlines()]
    valid = [json.loads(x) for x in checked(files['validation']).splitlines()]
    mask = json.loads(checked(files['mask']))
    identity = binding['identity']
    if (mask['dataset'],mask['line'],mask['seed']) != (identity['dataset'],identity['protocol'],identity['seed']):
        raise ValueError('Input mask identity mismatch')
    if hashlib.sha256(canonical_bytes({k:v for k,v in mask.items() if k!='mask_sha256'})).hexdigest()!=mask['mask_sha256']:
        raise ValueError('Mask content changed')
    ids = [r['sample_id'] for r in rows]; labels = [r['observed_label'] for r in rows]
    if [r['original_row_index'] for r in rows] != list(range(len(rows))): raise ValueError('Training order changed')
    for values, key in ((ids,'sample_id_order_sha256'),(labels,'observed_labels_sha256')):
        if hashlib.sha256(canonical_bytes(values)).hexdigest()!=mask[key]: raise ValueError('Observed view changed')
    for key,y in [('R',0),('K',1),('U',-1)]:
        if [i for i,v in enumerate(labels) if v==y]!=mask[key]['indices']: raise ValueError('Mask visibility changed')
    group = binding['group_reference']
    gr = [json.loads(x) for x in checked(group).splitlines()]
    if [(r['original_row_index'],r['sample_id']) for r in rows] != [(r['original_row_index'],r['sample_id']) for r in gr]:
        raise ValueError('Group reference order changed')
    groups = [r[group['field']] for r in gr]
    if hashlib.sha256(canonical_bytes(groups)).hexdigest()!=binding['groups_sha256']: raise ValueError('Groups changed')
    if any(r['observed_label'] not in (0,1) for r in valid): raise ValueError('Invalid validation labels')
    if set(ids)&{r['sample_id'] for r in valid}: raise ValueError('Train/validation overlap')
    train = ObservedDataset(tuple(ids),tuple(r['text'] for r in rows),tuple(tuple(g) for g in groups),tuple(labels))
    val = ObservedDataset(tuple(r['sample_id'] for r in valid),tuple(r['text'] for r in valid),
                          tuple(tuple(r.get('group_key',r.get('group',['all']))) for r in valid),tuple(r['observed_label'] for r in valid))
    return SimpleNamespace(train=train,valid=val,mask=mask,provenance=binding)

def load_no_mining_data(binding):
    """Authenticate only observed R/K rows and known-only group references.

    Original row indices remain in provenance; compact local indices preserve
    all original sample ordering and unchanged group-aware RNG draw positions.
    U text, U features and hidden labels are not opened or tokenized.
    """
    from pdpl_frd.canonical_data import ObservedDataset, canonical_bytes
    files = binding['files']
    known = [json.loads(line) for line in checked(files['known_train']).splitlines()]
    valid = [json.loads(line) for line in checked(files['validation']).splitlines()]
    mask = json.loads(checked(files['mask']))
    identity = binding['identity']
    if (mask['dataset'],mask['line'],mask['seed']) != (identity['dataset'],identity['protocol'],identity['seed']):
        raise ValueError('No-mining mask identity mismatch')
    if hashlib.sha256(canonical_bytes({k:v for k,v in mask.items() if k!='mask_sha256'})).hexdigest()!=mask['mask_sha256']:
        raise ValueError('No-mining mask content changed')
    permitted={'original_row_index','sample_id','text','observed_label','group','group_key'}
    for rows in (known,valid):
        if not rows or any(set(row)-permitted for row in rows) or set(r['observed_label'] for r in rows)!={0,1}:
            raise ValueError('No-mining requires observed-only known/validation rows')
    indices=[r['original_row_index'] for r in known]
    if indices!=sorted(set(indices)) or indices!=sorted(mask['R']['indices']+mask['K']['indices']):
        raise ValueError('Known view differs from original R/K order')
    for group,target in [('R',0),('K',1)]:
        selected=[r for r in known if r['observed_label']==target]
        if [r['original_row_index'] for r in selected]!=mask[group]['indices'] or [r['sample_id'] for r in selected]!=mask[group]['sample_ids']:
            raise ValueError('Known view differs from frozen '+group+' membership')
    reference=binding['known_group_reference']
    groups=[json.loads(line) for line in checked(reference).splitlines()]
    if [(r['original_row_index'],r['sample_id']) for r in groups]!=[(r['original_row_index'],r['sample_id']) for r in known]:
        raise ValueError('Known-only group reference differs from known row identities')
    if any(set(row)-{'original_row_index','sample_id',reference['field']} for row in groups):
        raise ValueError('Known-only group reference contains extra data fields')
    values=[r[reference['field']] for r in groups]
    if hashlib.sha256(canonical_bytes(values)).hexdigest()!=binding['known_groups_sha256']:
        raise ValueError('Known-only group content changed')
    if {r['sample_id'] for r in known}&{r['sample_id'] for r in valid}:
        raise ValueError('Known/validation identities overlap')
    train=ObservedDataset(tuple(r['sample_id'] for r in known),tuple(r['text'] for r in known),
                          tuple(tuple(g) for g in values),tuple(r['observed_label'] for r in known))
    validation=ObservedDataset(tuple(r['sample_id'] for r in valid),tuple(r['text'] for r in valid),
            tuple(tuple(r.get('group_key',r.get('group',['all']))) for r in valid),tuple(r['observed_label'] for r in valid))
    return SimpleNamespace(train=train,valid=validation,mask=mask,provenance={
        'binding':binding,'local_to_original_row_indices':indices,'U_text_loaded':False,
        'no_mining_known_only_compaction':'original R/K row and group order preserved; original sampler unchanged'})


def verify_package(expected):
    if sha(ROOT/'package_manifest.json')!=expected: raise ValueError('Package anchor changed')
    package=read(ROOT/'package_manifest.json')
    # Deployment authenticated all bytes. A worker verifies code/contracts here;
    # only its own selected data are opened and authenticated under InputAudit.
    for entry in package['files']:
        if not entry['path'].startswith(('inputs/','groups/','reference_results/')): checked(entry)
    return package

def run(job_id, package_sha, check_only=False):
    package=verify_package(package_sha)
    runtime=read(ROOT/'runtime.json'); grid=read(ROOT/'grid.json')
    if not check_only and runtime.get('deployment_binding_complete') is not True: raise RuntimeError('Current-server runtime binding incomplete; training forbidden')
    matches=[j for j in grid['trajectories'] if j['job_id']==job_id]
    if len(matches)!=1: raise ValueError('Unknown job')
    job=matches[0]; method=job['method']
    if method not in ABLATIONS:raise ValueError('Method outside four-mechanism scope')
    if not check_only and method=='no_preference_loss':raise RuntimeError('Exact completed NoPreference source is immutable; new training is forbidden')
    if len(grid['trajectories'])!=192 or len({j['job_id'] for j in grid['trajectories']})!=192: raise ValueError('Grid changed')
    binding=json.loads(checked(job['input_manifest']))
    env=runtime['environment']
    for name,value in runtime['library_versions'].items():
        if importlib.metadata.version(name)!=value: raise ValueError('Runtime version changed: '+name)
    if (ROOT/'RUN_STOP.json').exists(): raise RuntimeError('Existing STOP; no implicit retry')
    output=safe(job['output_relative']) if not check_only else ROOT/'checks'/f'{job_id}__{os.getpid()}'
    if output.exists(): raise FileExistsError('Existing output cannot be overwritten')
    if check_only:
        output.parent.mkdir(parents=True,exist_ok=True); os.environ['CUDA_VISIBLE_DEVICES']=''
    imports()
    allowed=[safe(e['path']) for e in package['files'] if e['path'].endswith('.py')]
    allowed += [safe(job['input_manifest']['path'])]
    keys=('known_train','validation','mask') if method=='no_mining' else ('observed_train','known_train','validation','mask')
    allowed += [safe(binding['files'][k]['path']) for k in keys]
    if method in ABLATIONS: allowed += [safe(binding['known_group_reference' if method=='no_mining' else 'group_reference']['path'])]
    if method=='setfit':
        receipt=read(runtime['setfit_complete_acceptance'])
        if receipt['status']!='PASS_IMPORT_SOURCE_AND_CACHE_ONLY':raise ValueError('SetFit model cache acceptance pending')
        if receipt['python_executable']!=runtime['setfit_python']:raise ValueError('SetFit accepted interpreter changed')
        expected={e['name']:e['sha256'] for e in runtime['labse_model_files']}
        if {e['name']:e['sha256'] for e in receipt['model_cache']['files']}!=expected:raise ValueError('SetFit accepted model identity changed')
        model_files=runtime['labse_model_files']; snapshot=runtime['labse_snapshot']
    else:
        model_files=env['model_cache']['files']; snapshot=runtime['model_snapshot']
    allowed += [Path(snapshot)/e['name'] for e in model_files]
    for e in model_files:
        p=Path(snapshot)/e['name']
        if sha(p)!=e['sha256']: raise ValueError('Pretrained model identity changed: '+e['name'])
    if not check_only and job['replicate']=='replicate_2':
        # Dedup only reads this new scope's authenticated completed repeat 1.
        repeat_one=safe('run_outputs/'+job['configuration_id']+'/replicate_1')
        completion=read(repeat_one/'completion.json')
        reference=repeat_one/'best.pt'
        expected_identity={'dataset':job['dataset'],'line':job['protocol'],'seed':job['seed'],'method':method,'replicate':'replicate_1'}
        if completion['identity']!=expected_identity or completion['optimizer_steps']!=1000 or completion['status']!='COMPLETE_MECHANISM_REPLICATE_GATE_PENDING':
            raise ValueError('Repeat-1 dedup source identity changed')
        if sha(reference)!=completion['artifacts']['best.pt']:
            raise ValueError('Repeat-1 dedup source bytes changed')
        allowed.append(reference)
    sidecar=output.parent/('access_'+output.name+'.json')
    from access_audit import InputAudit
    audit=InputAudit(ROOT,allowed,output,sys.prefix,sidecar,env['runtime_read_permissions'])
    if method=='setfit':
        for library in runtime['setfit_library_roots']:
            p=Path(library).resolve()
            if p.name!='site-packages' or ROOT.is_relative_to(p): raise ValueError('Invalid inherited library root')
            audit.library_roots.add(p)
    audit.prepare_runtime_directory(); audit.install()
    import torch
    from pdpl_frd.canonical_runtime import configure,TokenizedView,make_transformer_model,json_bytes
    from pdpl_frd.reproducibility import execution_settings,state_sha256
    configure(job['seed'])
    if execution_settings()!=env['execution_settings']: raise ValueError('Execution settings changed')
    common=runtime['common_config']; anchor=runtime['initialization']['by_seed'][str(job['seed'])]
    context={'stage':ROOT.name,'dataset':job['dataset'],'line':job['protocol'],'seed':job['seed'],
        'method':method,'mask_sha256':binding['mask_sha256'],'grid_sha256':sha(ROOT/'grid.json') if ROOT/'grid.json' in allowed else runtime['grid_sha256'],
        'runner_package_sha256':package_sha,'source_hashes':runtime['frozen_source_hashes'],
        'shared_initialization_sha256':anchor['shared_path_sha256'],
        'hidden_truth_access':False,'test_files_opened':0,'post_development_extension':True}
    if method in ABLATIONS:
        from transformers import AutoTokenizer
        data=load_no_mining_data(binding) if method=='no_mining' else load_ablation_data(binding)
        tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
        train=TokenizedView(data.train,tokenizer,common['max_length']); valid=TokenizedView(data.valid,tokenizer,common['max_length'])
        context.update(data=data.provenance,validation_sample_ids=list(data.valid.sample_ids),
                       validation_labels_sha256=state_sha256(valid.labels))
        from mechanism_engine import make_model
        model=make_model(snapshot,common,job['seed'],method)
        actual=model.initialization_hashes()
        if actual['shared_path_sha256']!=anchor['shared_path_sha256'] or (method!='no_disentanglement' and any(actual[k]!=anchor[k] for k in ('private_pdpl_sha256','full_A3_model_sha256','protocol'))):
            raise ValueError('Historical initialization mismatch')
        if check_only:
            result={'status':'PASS','job_id':job_id,'initialization':actual,'denied_accesses':audit.record()['denied_accesses'],
                    'train_rows':len(data.train),'validation_rows':len(data.valid),'model_forward_calls':0,'optimizer_updates':0}
            put(output/'check.json',result)
            if result['denied_accesses']: raise PermissionError('Denied access in check')
            return result
        if not torch.cuda.is_available(): raise RuntimeError('Authorized GPU unavailable')
        from mechanism_engine import MechanismEngine
        engine=MechanismEngine(model,train,valid,data,common,runtime['paper_spec_math'],output,job['replicate'],context,'cuda',variant=method)
    else:
        raise ValueError('Only four mechanism ablations are in scope')
        from baseline_runtime import make_baseline_engine
        # Local-path aliases are deployment paths of the same authenticated bytes.
        portable={**binding,'files':{k:{**v,'deployed_path':str(safe(v['path']))} for k,v in binding['files'].items()}}
        engine=make_baseline_engine(method,portable,common,context,job['replicate'],output,'cpu' if check_only else 'cuda',audit,snapshot)
        if check_only:
            result={'status':'PASS','job_id':job_id,'denied_accesses':audit.record()['denied_accesses'],'model_forward_calls':0,'optimizer_updates':0}
            put(output/'check.json',result)
            if result['denied_accesses']: raise PermissionError('Denied access in check')
            return result
    if json.loads(json_bytes(engine.optimizer.defaults))!=runtime['optimizer_defaults']:
        raise ValueError('Optimizer defaults changed')
    engine.fit()
    access=audit.record()
    put(sidecar,{'job_id':job_id,'configuration_id':job['configuration_id'],'package_sha256':package_sha,
        'completion_sha256':sha(output/'completion.json'),'access':access,'test_files_read':0,'hidden_truth_read':False})
    if access['denied_accesses']: raise PermissionError('Denied access during worker execution')
    return {'status':'COMPLETE_REPRO_GATE_PENDING','job_id':job_id}

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--job-id',required=True); ap.add_argument('--package-sha256',required=True); ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    try: print(json.dumps(run(args.job_id,args.package_sha256,args.check)))
    except Exception as e:
        print(json.dumps({'status':'FAILED','job_id':args.job_id,'type':type(e).__name__,'message':str(e)}),flush=True)
        raise
