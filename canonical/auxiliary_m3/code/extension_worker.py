"""Observed-view/path adaptation; all scientific training functions are inherited unchanged."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import stage_io as io

for k, v in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
             'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
             'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}.items(): os.environ[k] = v
sys.dont_write_bytecode = True

def run(job_index, anchor, check_only=False):
    m, anchor = io.manifest(anchor)
    if type(job_index) is not int or not 0 <= job_index < 12: raise ValueError('Job index outside M3 grid')
    job = m['jobs'][job_index]
    if (io.STAGE / 'RUN_STOP.json').exists(): raise RuntimeError('Existing STOP; no implicit retry')
    for name, value in m['library_versions'].items():
        if importlib.metadata.version(name) != value: raise ValueError('Frozen library changed: ' + name)
    if check_only: os.environ['CUDA_VISIBLE_DEVICES'] = ''
    output = io.safe(job['output']) if not check_only else io.STAGE / 'checks' / ('job_' + str(job_index) + '_' + str(os.getpid()))
    if output.exists(): raise FileExistsError('Existing output cannot be overwritten')
    prepared = m['prepared'][job['dataset']]
    allowed = [io.safe(e['path']) for e in m['immutable_files'] if e['path'].endswith('.py')]
    allowed += [io.safe(prepared['train_views'][str(job['seed'])]), io.safe(prepared['masks'][str(job['seed'])]),
                io.safe(prepared['validation_view']), io.safe(prepared['feature_file'])]
    allowed += [Path(m['snapshot']) / e['name'] for e in m['model_identity']['files']]
    from m2_access_audit import M2InputAudit
    audit = M2InputAudit(io.STAGE, allowed, output, sys.prefix, None, m['runtime_read_permissions'],
                        null_device_permission=m['null_device_permission'],
                        null_open_operations=m['null_device_open_operations'])
    audit.prepare_runtime_directory(); audit.install()
    import numpy as np
    import torch
    from train_runner import load_data, build_model, AuxiliaryEngine
    from pdpl_frd.canonical_runtime import configure, TokenizedView, environment_record
    from pdpl_frd.reproducibility import execution_settings, state_sha256
    configure(job['seed'])
    if execution_settings() != m['execution_settings']: raise ValueError('Frozen deterministic configuration changed')
    data = load_data(m, job['dataset'], job['seed'])
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(m['snapshot'], local_files_only=True)
    common = m['common_config']
    train, valid = [TokenizedView(v, tokenizer, common['max_length']) for v in (data.train, data.valid)]
    reference = m['m1_bindings'][job['dataset'] + '/' + str(job['seed'])]
    if train.fingerprint() != reference['tokenized_train_sha256'] or valid.fingerprint() != reference['tokenized_validation_sha256']:
        raise ValueError('Tokenized observed data differ from corresponding frozen M1')
    fpath = io.safe(prepared['feature_file'])
    with np.load(fpath, allow_pickle=False) as f:
        features = {s: f['llm_' + s].copy() for s in ('train', 'validation')}
        validity = {s: f['cue_valid_' + s].copy() for s in ('train', 'validation')}
    model, initial = build_model(m['snapshot'], common, job['seed'], job['method'])
    for key in ('shared_path_sha256', 'private_pdpl_sha256', 'full_A3_model_sha256'):
        if initial['core'][key] != reference['initialization'][key]: raise ValueError('Initialization differs from frozen M1')
    if check_only:
        environment = environment_record()  # Exercise the same runtime metadata call as real training.
        result = {'status': 'PASS', 'job': job, 'core_initialization': initial['core'], 'environment': environment,
                  'model_forward_calls': 0, 'optimizer_updates': 0, 'denied_accesses': audit.record()['denied_accesses']}
        io.once(output / 'check.json', result)
        if result['denied_accesses']: raise PermissionError('Import/data/initialization denied access')
        return result
    if not torch.cuda.is_available(): raise RuntimeError('GPU unavailable; no CPU substitute')
    context = {'identity': {k: job[k] for k in ('dataset', 'seed', 'method')}, 'line': 'A',
               'manifest_sha256': anchor, 'cache_identity': m['cache_identity'],
               'feature_file_sha256': io.sha(fpath), 'data': data.provenance, 'environment': environment_record(),
               'tokenized_train_sha256': train.fingerprint(), 'tokenized_validation_sha256': valid.fingerprint(),
               'validation_sample_ids': list(data.valid.sample_ids), 'validation_labels_sha256': state_sha256(valid.labels),
               'method_specification_frozen_core_parameters_jointly_trained': True}
    engine = AuxiliaryEngine(model, train, valid, data, common, m['paper_spec_math'], output,
                             job['replicate'], context, 'cuda', features=features, cue_valid=validity, initial=initial)
    if json.loads(io.encoded(engine.optimizer.defaults)) != m['optimizer_defaults']:
        raise ValueError('Optimizer defaults changed')
    engine.fit()
    record = audit.record()
    io.once(output / 'file_access_audit.json', {'test_accesses': 0, 'network_requests': 0,
            'denied_accesses': record['denied_accesses'], 'boundary_enforced': record['read_allowlist_enforced'],
            'runtime_device_binding': record['runtime_device_binding'],
            'runtime_device_accesses': record['runtime_device_accesses'],
            'runtime_device_allowed_operations': record['runtime_device_allowed_operations']})
    if record['denied_accesses']: raise PermissionError('Input audit failed')
    return {'status': 'COMPLETE_REPLICATE_GATE_PENDING', 'job': job, 'optimizer_updates': 1000}

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--job-index', type=int, required=True)
    p.add_argument('--manifest-sha256', required=True); p.add_argument('--check', action='store_true')
    a = p.parse_args()
    try: print(json.dumps(run(a.job_index, a.manifest_sha256, a.check)), flush=True)
    except Exception as e:
        print(json.dumps({'status': 'FAILED', 'type': type(e).__name__, 'message': str(e)}), flush=True)
        raise
