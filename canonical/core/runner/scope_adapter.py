"""Ott/DIF scope adapter; frozen mathematical engines are never edited.

Default commands only inspect CPU preparation. All execution commands first
require a separate, explicit, scope-bound GPU authorization and deployment
acceptance. This package does not grant that authorization and contains no test
export entry point. No project ML module is imported before the execution gate.
"""
from pathlib import Path
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import stat
import subprocess
import sys
import sysconfig
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
GRID_NAME = 'ott_difraud_frozen_grid.json'
DATASETS = ('ott_op_spam_corpus', 'difraud_product_reviews')
SEEDS = (42, 2024, 2025)
REPS = ('replicate_1', 'replicate_2')
METHODS = {'A1':'A', 'A2':'A', 'M1':'A', 'B1':'B', 'B2':'B', 'Revised_v1':'B'}
sys.dont_write_bytecode = True
_EXECUTION_STARTED = False

def digest(payload):
    return hashlib.sha256(payload).hexdigest()

def bytes_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8') + b'\n'

def safe(relative):
    relative = str(relative)
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Path must be scope-relative without traversal')
    resolved = (ROOT / p).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError('Path escapes isolated scope')
    return resolved

def checked(entry):
    p = safe(entry['path'])
    if p.name.lower() == 'test.csv':
        raise PermissionError('Test files are outside this training package')
    data = p.read_bytes()
    if digest(data) != entry['sha256'] or ('bytes' in entry and len(data) != entry['bytes']):
        raise ValueError('Hash/length mismatch: ' + entry['path'])
    return data

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_new(path, value):
    path = Path(path)
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError('Output outside isolated scope')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(bytes_json(value))

def load_grid():
    payload = (ROOT / GRID_NAME).read_bytes()
    grid = json.loads(payload)
    if (tuple(grid['new_core_datasets']) != DATASETS or tuple(grid['seeds']) != SEEDS
            or tuple(grid['replicates']) != REPS or len(grid['configurations']) != 36
            or len(grid['trajectories']) != 72 or grid['scope_date'] != '2026-10-10'):
        raise ValueError('Scope differs from CPU-authorized Ott/DIF 36/72 grid')
    actual = set()
    for job in grid['trajectories']:
        key = (job['dataset'], job['seed'], job['method'], job['replicate'])
        if (key in actual or key[0] not in DATASETS or key[1] not in SEEDS or type(key[1]) is not int
                or key[2] not in METHODS or key[3] not in REPS or job['protocol'] != METHODS[key[2]]):
            raise ValueError('Invalid, duplicated or out-of-scope job')
        actual.add(key)
        expected = f"{job['protocol']}__{job['dataset']}__seed_{job['seed']}__{job['method']}"
        if job['configuration_id'] != expected or job['job_id'] != expected + '__' + job['replicate']:
            raise ValueError('Job ID not bound to dataset/protocol/seed/method/replicate')
        if job['output_relative'] != f"run_outputs/{expected}/{job['replicate']}":
            raise ValueError('Output path not isolated to unique trajectory')
    return grid, digest(payload)

def select_job(grid, job_id):
    matches = [j for j in grid['trajectories'] if j['job_id'] == job_id]
    if len(matches) != 1:
        raise ValueError('Unknown or ambiguous job')
    return matches[0]

def verify_sources(grid):
    manifest = json.loads(checked(grid['source_manifest']))
    for entry in manifest['source_files'] + manifest['contract_copies']:
        checked(entry)
    return manifest

def verify_adapter_package(expected_package_sha256):
    path = ROOT / 'manifests/runner_integrity_manifest.json'
    payload = path.read_bytes()
    if not expected_package_sha256 or digest(payload) != expected_package_sha256:
        raise PermissionError('Missing or changed external adapter package anchor')
    package = json.loads(payload)
    for entry in package['files']:
        checked(entry)
    return package

def verify_authorization(auth, grid_sha, job_ids, package_sha):
    # Keep this check first. CPU default cannot reach imports, a model, or CUDA.
    if auth.get('training_authorized') is not True or auth.get('gpu_activation_authorized') is not True:
        raise PermissionError('TRAINING_NOT_AUTHORIZED: CPU preparation grants no execution permission')
    if (auth.get('scope') != ROOT.name or auth.get('grid_sha256') != grid_sha
            or auth.get('runner_package_sha256') != package_sha):
        raise PermissionError('Authorization does not bind this scope/grid/runner')
    for key in ('test_execution_authorized','llm_generation_authorized'):
        if auth.get(key) is not False:
            raise PermissionError('This runner has no test or LLM authority')
    approval = auth.get('approval_reference')
    if not isinstance(approval, dict) or not approval.get('user_message_id') or not approval.get('approved_at'):
        raise PermissionError('Explicit later user approval reference is missing')
    if not set(job_ids).issubset(set(auth.get('approved_job_ids', []))):
        raise PermissionError('Requested job is not explicitly approved')
    if auth.get('device') != 'cuda':
        raise PermissionError('Training requires separately approved GPU; CPU preflight cannot train')
    if not auth.get('environment_acceptance') or not auth.get('initialization_reference'):
        raise PermissionError('Deployment environment and initialization evidence are not bound')

def load_execution(job_ids, package_sha):
    grid, grid_sha = load_grid()
    auth = read(ROOT / 'manifests/execution_authorization.json')
    verify_authorization(auth, grid_sha, job_ids, package_sha)
    verify_adapter_package(package_sha)
    sources = verify_sources(grid)
    environment = json.loads(checked(auth['environment_acceptance']))
    if (environment.get('status') != 'PASS' or environment.get('grid_sha256') != grid_sha
            or environment.get('gpu_execution_accepted') is not True
            or environment.get('python_executable') != sys.executable):
        raise PermissionError('CPU-only evidence is not deployment GPU acceptance')
    if (Path(environment['research_root']).resolve() != ROOT.parents[1]
            or Path(environment['python_environment_root']).resolve() != Path(sys.prefix).resolve()
            or ROOT.is_relative_to(Path(environment['python_environment_root']).resolve())):
        raise PermissionError('Research/environment roots cannot widen runtime permissions')
    if (environment.get('python_version') != platform.python_version()
            or environment.get('platform_system') != platform.system()):
        raise PermissionError('Live Python/OS differs from accepted deployment environment')
    versions=environment.get('library_versions',{})
    if not all(name in versions for name in ('torch','transformers','tokenizers','numpy','scikit-learn')):
        raise PermissionError('Deployment dependency versions are not fully bound')
    for name,version in versions.items():
        if importlib.metadata.version(name)!=version:
            raise PermissionError('Live dependency changed after environment acceptance: '+name)
    initial = json.loads(checked(auth['initialization_reference']))
    if initial.get('status') != 'PASS' or initial.get('grid_sha256') != grid_sha:
        raise PermissionError('Initialization evidence missing or not scope-bound')
    if set(initial.get('by_seed', {})) != {str(s) for s in SEEDS}:
        raise PermissionError('All three seeded initialization references are required')
    expected = json.loads(checked(grid['historical_initialization_expected']))
    if initial['by_seed'] != expected['by_seed']:
        raise PermissionError('Deployment initialization must equal historical expected states; new local hashes cannot replace them')
    for seed in SEEDS:
        if not all(initial['by_seed'][str(seed)].get(k) for k in
                   ('shared_path_sha256','private_pdpl_sha256','full_A3_model_sha256','protocol')):
            raise PermissionError('Incomplete initialization reference')
    if any((ROOT / 'run_outputs').glob('**/failure.json')) or (ROOT / 'RUN_STOP.json').exists():
        raise PermissionError('Existing failure/STOP: no automatic continuation')
    for path in (ROOT / 'run_outputs').glob('*/pair_gate.json'):
        if read(path).get('status') != 'PASS':
            raise PermissionError('Existing non-PASS pair gate: no other configurations may run')
    return grid, grid_sha, auth, sources, environment, initial

class InputAudit:
    """Read allowlist under research root; only this run may write outputs.

    Third-party libraries under the accepted Python environment and the exact
    approved model files are readable. Training cannot read CSVs, old results,
    other experiment data, secrets, or another method's inputs. The only phase
    transition enlarges Revised's input set after step 200.
    """
    def __init__(self, research_root, allowed, output, env_root, sidecar=None, runtime_read_permissions=()):
        self.research_root = Path(research_root).resolve()
        self.allowed = {Path(p).resolve() for p in allowed}
        self.output = Path(output).resolve()
        self.env_root = Path(env_root).resolve()
        self.sidecar = None if sidecar is None else Path(sidecar).resolve()
        self.library_roots = {self.env_root}
        for name in ('stdlib','platstdlib','purelib','platlib'):
            value=sysconfig.get_path(name)
            if value:
                root=Path(value).resolve()
                if not self.research_root.is_relative_to(root):
                    self.library_roots.add(root)
        self.system_read_files={Path(p).resolve() for p in
            ('/proc/cpuinfo','/proc/meminfo','/proc/self/maps','/etc/os-release')}
        self.reads, self.denied = set(), []
        self.phase = 'warmup_or_main'
        self.phase_reads = {'warmup_or_main': set(), 'progressive': set()}
        # Exact runtime metadata; no parent directory is added to the allowlist.
        self.runtime_reads = {}
        self.absent_runtime_probes = set()
        self.runtime_scratch = None
        hf_version = Path('/root/.cache/huggingface/hub/version.txt')
        python_zip = Path(sys.base_prefix) / 'lib' / f'python{sys.version_info.major}{sys.version_info.minor}.zip'
        timezone = Path('/usr/share/zoneinfo/UTC')
        proc_stat = Path('/proc/stat')
        for item in runtime_read_permissions:
            path = Path(item['path'])
            if path not in (hf_version, python_zip, timezone, proc_stat) or str(path) in self.runtime_reads:
                raise PermissionError('Runtime metadata path not supported or duplicated')
            target = Path('/usr/share/zoneinfo/Etc/UTC') if path == timezone else path
            if path.resolve() != target or item.get('resolved') != str(target):
                raise PermissionError('Runtime metadata target changed')
            if path == python_zip:
                if item.get('state') != 'absent_probe' or str(path) not in sys.path:
                    raise PermissionError('ZIP permission must identify the absent interpreter search path')
                try:
                    path.lstat()
                except FileNotFoundError:
                    self.runtime_reads[str(path)] = {'state': 'absent_probe'}
                else:
                    raise PermissionError('Accepted absent interpreter ZIP path is now present')
                continue
            before = target.lstat()
            lexical = path.lstat()
            if not stat.S_ISREG(before.st_mode):
                raise PermissionError('Runtime metadata must resolve to a regular file')
            if path == timezone:
                if not path.is_symlink() or os.readlink(path) != 'Etc/UTC' or item.get('link') != 'Etc/UTC':
                    raise PermissionError('Timezone link identity changed')
            elif path.is_symlink():
                raise PermissionError('Unexpected runtime metadata symlink')
            if path == proc_stat:
                if (item.get('state') != 'proc_metadata_read_only'
                        or (before.st_dev, before.st_ino) != (item['device'], item['inode'])):
                    raise PermissionError('Kernel metadata identity changed')
                signature = (before.st_dev, before.st_ino, before.st_mode)
                lexical_signature = None
            else:
                if item.get('state') != 'regular_read_only' or before.st_size != item['size']:
                    raise PermissionError('Runtime file identity changed')
                payload = target.read_bytes()
                if digest(payload) != item['sha256'] or (path == hf_version and int(payload.decode('ascii')) < 1):
                    raise PermissionError('Runtime file content changed or requires migration')
                signature = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                lexical_signature = (lexical.st_dev, lexical.st_ino, lexical.st_mtime_ns, lexical.st_ctime_ns)
                after = target.lstat()
                if signature != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                    raise PermissionError('Runtime file changed during binding')
            self.runtime_reads[str(path)] = {'state': item['state'], 'target': target,
                                             'signature': signature, 'lexical_signature': lexical_signature}

    def prepare_runtime_directory(self):
        scratch = self.output.parent / ('runtime_' + self.output.name)
        if scratch.resolve() != scratch or not scratch.is_relative_to(self.research_root):
            raise PermissionError('Runtime scratch must be an isolated research-scope sibling')
        scratch.mkdir(parents=True, exist_ok=False)
        self.runtime_scratch = scratch
        for name in ('TMPDIR', 'TEMP', 'TMP'):
            os.environ[name] = str(scratch)

    def hook(self, event, args):
        if event in ('socket.connect', 'socket.connect_ex'):
            raise PermissionError('Offline execution only: network connection forbidden')
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1], args[2]
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if (p.name.lower() == 'test' or p.name.lower().startswith('test.')
                or '.secrets' in [part.lower() for part in p.parts]):
            self.denied.append(str(p))
            raise PermissionError('Test/secrets access forbidden on every filesystem root')
        if (p.is_relative_to(self.output) or p == self.sidecar or p == ROOT/'RUN_STOP.json'
                or (self.runtime_scratch is not None and p.is_relative_to(self.runtime_scratch))):
            return
        if writing:
            self.denied.append(str(p))
            raise PermissionError('Writes outside own run/sidecar/STOP are forbidden: ' + str(p))
        lexical = Path(os.fsdecode(args[0])).absolute()
        runtime = self.runtime_reads.get(str(lexical))
        if runtime is not None:
            if runtime['state'] == 'absent_probe':
                try:
                    lexical.lstat()
                except FileNotFoundError:
                    self.absent_runtime_probes.add(str(lexical))
                    return  # Keep native missing-file semantics; never create a ZIP.
                self.denied.append(str(lexical))
                raise PermissionError('Accepted absent interpreter ZIP path appeared')
            current = p.lstat()
            if runtime['state'] == 'proc_metadata_read_only':
                identity = (current.st_dev, current.st_ino, current.st_mode)
                lexical_ok = not lexical.is_symlink()
            else:
                identity = (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns, current.st_ctime_ns)
                link_stat = lexical.lstat()
                lexical_ok = ((link_stat.st_dev, link_stat.st_ino, link_stat.st_mtime_ns, link_stat.st_ctime_ns)
                              == runtime['lexical_signature'])
            if p != runtime['target'] or not lexical_ok or identity != runtime['signature']:
                self.denied.append(str(lexical))
                raise PermissionError('Bound runtime metadata changed after acceptance')
            self.reads.add(str(p))
            self.phase_reads[self.phase].add(str(p))
            return
        library_read = not writing and (any(p.is_relative_to(root) for root in self.library_roots)
                                        or p in self.system_read_files)
        if not writing and p.suffix == '.pyc' and p.parent.name == '__pycache__':
            library_read = library_read or p.parent.parent.joinpath(p.name.split('.')[0] + '.py') in self.allowed
        if writing or (p not in self.allowed and not library_read):
            self.denied.append(str(p))
            raise PermissionError('Input/phase boundary violation: ' + str(p))
        self.reads.add(str(p))
        self.phase_reads[self.phase].add(str(p))

    def install(self):
        sys.addaudithook(self.hook)

    def progressive(self, file_entry, step, receipt_path, mask_entry=None):
        if self.phase != 'warmup_or_main' or step != 200 or not Path(receipt_path).is_file():
            raise PermissionError('Progressive inputs require completed warm-up boundary')
        self.allowed.add(safe(file_entry['path']))
        if mask_entry is not None:
            self.allowed.add(safe(mask_entry['path']))
        self.phase = 'progressive'

    def record(self):
        return {'project_reads': sorted(self.reads), 'denied_accesses': self.denied,
                'phase_reads': {k: sorted(v) for k,v in self.phase_reads.items()},
                'read_allowlist_enforced': True, 'test_files_read': 0,
                'absent_runtime_probes': sorted(self.absent_runtime_probes),
                'runtime_scratch': str(self.runtime_scratch) if self.runtime_scratch is not None else None}

def load_view(entry, known_only=False):
    from pdpl_frd.canonical_data import ObservedDataset
    rows = [json.loads(line) for line in checked(entry).splitlines()]
    expected = {'original_row_index','sample_id','text','group','observed_label'}
    if not rows or any(set(row) != expected for row in rows):
        raise ValueError('Observed input has extra/missing fields')
    if any(type(row['observed_label']) is not int or row['observed_label'] not in (-1,0,1)
           or not isinstance(row['text'],str) or row['group'] != ['all'] for row in rows):
        raise ValueError('Observed-only/group semantics violated')
    if known_only and any(row['observed_label'] < 0 for row in rows):
        raise ValueError('Known-only method received U')
    indices = tuple(row['original_row_index'] for row in rows)
    if list(indices) != sorted(set(indices)):
        raise ValueError('Original row order changed')
    return ObservedDataset(tuple(row['sample_id'] for row in rows), tuple(row['text'] for row in rows),
        tuple(tuple(row['group']) for row in rows), tuple(row['observed_label'] for row in rows)), indices

def load_inputs(manifest, known_only):
    train, indices = load_view(manifest['files']['known_train' if known_only else 'observed_train'], known_only)
    valid, _ = load_view(manifest['files']['validation'], True)
    mask = ({'dataset':manifest['dataset'],'seed':manifest['seed'],'line':manifest['line'],
             'mask_sha256':manifest['mask_sha256']} if known_only else json.loads(checked(manifest['files']['mask'])))
    if mask['mask_sha256'] != manifest['mask_sha256']:
        raise ValueError('Mask binding changed')
    return SimpleNamespace(train=train, valid=valid, mask=mask, original_indices=indices,
                           provenance=manifest['provenance'])

def source_trace(job, grid_sha, observed, indices):
    from pdpl_frd.canonical_ce_data import validate_replay_rows
    source = job['exposure_source']
    gate = read(safe(source['pair_gate_path']))
    if (gate.get('status') != 'PASS' or gate.get('configuration_id') != source['configuration_id']
            or gate.get('grid_sha256') != grid_sha or gate.get('full_steps_per_replicate') != 1000
            or gate.get('max_abs_validation_logit_diff') != 0.0 or gate.get('test_exported') is not False):
        raise ValueError('A2 requires complete same-configuration M1 pair gate')
    rep = job['replicate']
    binding = gate['replicate_bindings'][rep]
    if binding['replicate'] != rep or source['replicate'] != rep:
        raise ValueError('A2 cross-replicate replay is forbidden')
    trace_path = safe(source['trace_path'])
    payload = trace_path.read_bytes()
    if digest(payload) != binding['sampling_trajectory_sha256']:
        raise ValueError('Paired M1 exposure trace changed')
    complete_path = trace_path.parent / 'completion.json'
    if digest(complete_path.read_bytes()) != binding['completion_sha256']:
        raise ValueError('Paired M1 completion changed after pair gate')
    complete = read(complete_path)
    identity = complete['identity']
    if (identity['dataset'],identity['seed'],identity['replicate'],identity['line'],identity['method']) != (
        job['dataset'],job['seed'],rep,'A','paper_spec_pdpl'):
        raise ValueError('Replay identity does not match dataset/seed/protocol/replicate')
    rows = validate_replay_rows([json.loads(line) for line in payload.splitlines()], observed, indices)
    return rows, {'method':'paper_spec_pdpl','replicate':rep, 'trajectory_sha256':digest(payload),
        'pair_gate_sha256':digest(safe(source['pair_gate_path']).read_bytes()),
        'configuration_id':source['configuration_id'],'resampling':False}

def install_frozen_imports():
    sys.path.insert(0, str(ROOT / 'runner/frozen'))
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['MKL_NUM_THREADS'] = '4'

def run_one(job_id, package_sha):
    global _EXECUTION_STARTED
    grid, grid_sha, auth, sources, environment, initial = load_execution([job_id], package_sha)
    job = select_job(grid, job_id)
    output = safe(job['output_relative'])
    if output.exists():
        raise FileExistsError('No overwrite, rerun, retry or resume is authorized: ' + str(output))
    _EXECUTION_STARTED = True
    manifest = json.loads(checked(job['input_manifest']))
    is_revised = job['method'] == 'Revised_v1'
    known_only = job['method'] in ('A1','B1','Revised_v1')
    allowed = [safe(entry['path']) for entry in sources['source_files']]
    allowed.append(Path(__file__).resolve())  # Exact package-authenticated adapter source.
    allowed += [safe(job['input_manifest']['path']),
        safe(manifest['files']['validation']['path']), safe(manifest['files']['known_train' if known_only else 'observed_train']['path'])]
    if not known_only:
        allowed.append(safe(manifest['files']['mask']['path']))
    snapshot = Path(environment['model_snapshot']).resolve()
    allowed += [snapshot / entry['rfilename'] for entry in grid['official_model_manifest']['files']]
    if job['method'] == 'A2':
        src = job['exposure_source']
        allowed += [safe(src['pair_gate_path']), safe(src['trace_path']), safe(src['trace_path']).parent / 'completion.json']
    install_frozen_imports()
    sidecar = output.parent / ('access_' + job['replicate'] + '.json')
    if sidecar.exists():
        raise FileExistsError('Existing run access evidence cannot be replaced')
    audit = InputAudit(environment['research_root'], allowed, output, environment['python_environment_root'],sidecar,
                       environment.get('runtime_read_permissions', []))
    audit.prepare_runtime_directory()
    audit.install()
    import torch
    from transformers import AutoTokenizer
    from pdpl_frd.canonical_runtime import TokenizedView, configure, verify_model_cache, make_transformer_model, json_bytes
    from pdpl_frd.reproducibility import state_sha256, rng_state_snapshot, execution_settings
    actual_versions={name:str(importlib.import_module(module).__version__) for name,module in
        (('torch','torch'),('transformers','transformers'),('tokenizers','tokenizers'),('numpy','numpy'),('scikit-learn','sklearn'))}
    if any(environment['library_versions'][name]!=value for name,value in actual_versions.items()):
        raise RuntimeError('Actually imported dependency versions differ from accepted deployment records')
    # First GPU interaction can occur only after all independent authorization gates.
    configure(job['seed'])
    actual_backend=execution_settings()
    if (environment.get('execution_settings')!=actual_backend or torch.get_num_threads()!=4
            or os.environ.get('OMP_NUM_THREADS')!='4' or os.environ.get('MKL_NUM_THREADS')!='4'):
        raise RuntimeError('Live deterministic/precision/thread configuration differs from accepted deployment record')
    if not torch.cuda.is_available():
        raise RuntimeError('Authorized GPU unavailable; do not fall back to CPU training')
    common = grid['revised_common_config'] if is_revised else grid['common_config']
    weights = verify_model_cache(snapshot, grid['official_model_manifest'], common)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    data = load_inputs(manifest, known_only)
    train, valid = TokenizedView(data.train,tokenizer,common['max_length']), TokenizedView(data.valid,tokenizer,common['max_length'])
    anchor = initial['by_seed'][str(job['seed'])]
    context = {'stage':ROOT.name,'grid_sha256':grid_sha,'runner_package_sha256':package_sha,
        'dataset':job['dataset'],'seed':job['seed'],'identity':{k:job[k] for k in ('dataset','seed','protocol','method')},
        'source_hashes':{entry['path']:entry['sha256'] for entry in sources['source_files']},
        'data':data.provenance,'environment':environment,'model_cache':weights,
        'validation_sample_ids':list(data.valid.sample_ids),'validation_labels_sha256':state_sha256(valid.labels),
        'test_files_opened':0,'hidden_truth_access':False,
        'execution_scope':'real_CE_GPU_gate' if job['method'] in ('A1','A2','B1') else 'real_A3_GPU_gate'}
    if job['method'] in ('A1','A2','B1'):
        from pdpl_frd.canonical_ce_runtime import SharedCEModel
        from pdpl_frd.model import TransformerTextEncoder
        from pdpl_frd.canonical_ce_data import CEInputs
        if job['protocol'] == 'A':
            from pdpl_frd.canonical_a_ce import CEEngine
        else:
            from pdpl_frd.canonical_b_ce import CEEngine
        model = SharedCEModel(lambda: TransformerTextEncoder(str(snapshot),local_files_only=True),
                              common['hidden_dim'],common['dropout'],job['seed'])
        replay, sampling = (source_trace(job,grid_sha,data.train,data.original_indices) if job['method']=='A2'
            else (None, {'kind':'independent_balanced_known_labels','seed':job['seed']}))
        context['sampling_source'] = sampling
        prov = {**data.provenance,'shared_initialization_sha256':anchor['shared_path_sha256'],
                'optimizer_defaults':grid['optimizer_defaults']}
        inputs = CEInputs(data.train,data.valid,prov,replay,data.original_indices)
        engine = CEEngine(model,train,valid,inputs,common,job['implementation_method_id'],job['replicate'],output,context,'cuda',audit)
    else:
        model = make_transformer_model(snapshot,common,job['seed'])
        actual = model.initialization_hashes()
        if any(actual[k] != anchor[k] for k in ('shared_path_sha256','private_pdpl_sha256','full_A3_model_sha256','protocol')):
            raise ValueError('PDPL initialization differs from approved shared/private reference')
        if is_revised:
            from pdpl_frd.revised_v1_grid_runner import RevisedEngine
            config = {'common_config':common,'paper_spec_math':grid['paper_spec_math'],
                'revised_v1':grid['revised_v1_contract'],'optimizer_defaults':grid['optimizer_defaults'],
                'identity':{'line':'C','data_protocol':'B','dataset':job['dataset'],'seed':job['seed'],'method':'revised_pdpl_v1'}}
            def transition(engine, state):
                receipt = {'identity':engine.identity,'phase':'warmup_complete','optimizer_steps':200,
                    'known_train_sha256':manifest['files']['known_train']['sha256'],
                    'validation_sha256':manifest['files']['validation']['sha256'],
                    'model_state_sha256':state['model_sha256'],'optimizer_state_sha256':state['optimizer_sha256'],
                    'rng_state_sha256':state['rng_sha256'], 'U_files_opened':0,
                    'warmup_project_reads':audit.record()['project_reads']}
                write_new(output/'warmup_boundary_audit.json',receipt)
                audit.progressive(manifest['files']['observed_train'],engine.global_step,output/'warmup_boundary_audit.json',manifest['files']['mask'])
                progressive = load_inputs(manifest,False)
                tokens = TokenizedView(progressive.train,tokenizer,common['max_length'])
                write_new(output/'progressive_input_binding.json',{'tokenized_train_sha256':tokens.fingerprint(),
                    'counts':{k:len(progressive.mask[k]['indices']) for k in ('R','K','U')},
                    'receipt_sha256':digest((output/'warmup_boundary_audit.json').read_bytes()),
                    'model_unchanged_sha256':state_sha256(engine.model.state_dict()),
                    'optimizer_unchanged_sha256':state_sha256(engine.optimizer.state_dict()),
                    'rng_unchanged_sha256':state_sha256(rng_state_snapshot())})
                return progressive,tokens,receipt
            engine = RevisedEngine(model,train,valid,data,config,output,job['replicate'],context,'cuda',transition,audit)
        else:
            if job['protocol']=='A':
                from pdpl_frd.canonical_a_a3 import PaperSpecEngine
            else:
                from pdpl_frd.canonical_b_pdpl import PaperSpecEngine
            engine = PaperSpecEngine(model,train,valid,data,common,grid['paper_spec_math'],output,job['replicate'],context,'cuda')
    if json.loads(json_bytes(engine.optimizer.defaults)) != grid['optimizer_defaults']:
        raise ValueError('Optimizer defaults differ from frozen contract')
    engine.fit()
    # The frozen engine closes its inventory itself. Do not append to that inventory.
    # Persist access evidence in a separate completion-bound pair-directory file.
    completion_sha = digest((output/'completion.json').read_bytes())
    write_new(sidecar,{'job_id':job_id,'configuration_id':job['configuration_id'],
        'grid_sha256':grid_sha,'runner_package_sha256':package_sha,'completion_sha256':completion_sha,
        'access':audit.record(),'hidden_truth_allowed':False,'test_exported':False})
    return {'status':'COMPLETE_PAIR_GATE_PENDING','job_id':job_id,'access_sidecar':sidecar.relative_to(ROOT).as_posix()}

def gate_pair(configuration_id, package_sha):
    global _EXECUTION_STARTED
    grid, grid_sha = load_grid()
    matches = [c for c in grid['configurations'] if c['configuration_id']==configuration_id]
    if len(matches)!=1:
        raise ValueError('Unknown configuration')
    config = matches[0]
    grid, grid_sha, auth, sources, environment, initial = load_execution(config['replicate_jobs'],package_sha)
    _EXECUTION_STARTED = True
    pair = safe('run_outputs/' + configuration_id)
    if (pair/'pair_gate.json').exists():
        raise FileExistsError('Pair gate already exists; no replacement')
    install_frozen_imports()
    import torch
    from pdpl_frd.canonical_a_gates import _replicate, _equal_pair
    from pdpl_frd.canonical_runtime import file_sha256
    manifest = json.loads(checked(config['input_manifest']))
    method = config['method']
    data = load_inputs(manifest,method in ('A1','B1'))
    checks = []
    def check(name, passed):
        checks.append({'name':name,'passed':bool(passed)})
    records = []
    for rep in REPS:
        directory = pair/rep
        job = select_job(grid, configuration_id+'__'+rep)
        run = read(directory/'run_config.json')
        sidecar = read(pair/('access_'+rep+'.json'))
        access = sidecar['access']
        check(rep+':access_record_binding',sidecar['job_id']==job['job_id']
            and sidecar['grid_sha256']==grid_sha and sidecar['runner_package_sha256']==package_sha
            and sidecar['completion_sha256']==file_sha256(directory/'completion.json')
            and sidecar['hidden_truth_allowed'] is False and sidecar['test_exported'] is False
            and access['read_allowlist_enforced'] is True and access['test_files_read']==0
            and not access['denied_accesses'])
        observed_path=str(safe(manifest['files']['observed_train']['path']))
        known_path=str(safe(manifest['files']['known_train']['path']))
        mask_path=str(safe(manifest['files']['mask']['path']))
        check(rep+':no_raw_or_test_inputs',all(Path(p).suffix.lower()!='.csv' for p in access['project_reads']))
        if method in ('A1','B1'):
            check(rep+':known_only_access',known_path in access['project_reads']
                and observed_path not in access['project_reads'] and mask_path not in access['project_reads'])
        elif method=='Revised_v1':
            receipt=read(directory/'warmup_boundary_audit.json')
            check(rep+':warmup_input_boundary',receipt['optimizer_steps']==200 and receipt['U_files_opened']==0
                and observed_path not in access['phase_reads']['warmup_or_main']
                and mask_path not in access['phase_reads']['warmup_or_main']
                and observed_path in access['phase_reads']['progressive']
                and mask_path in access['phase_reads']['progressive']
                and known_path in access['phase_reads']['warmup_or_main'])
        else:
            check(rep+':observed_only_access',observed_path in access['project_reads'])
        check(rep+':new_scope_binding',run['context']['grid_sha256']==grid_sha
              and run['context']['runner_package_sha256']==package_sha and run['context']['stage']==ROOT.name
              and run['context']['hidden_truth_access'] is False and run['context']['test_files_opened']==0)
        if method=='Revised_v1':
            from pdpl_frd.revised_v1_grid_gates import _replicate as revised_replicate
            warm = load_inputs(manifest,True)
            anchor = initial['by_seed'][str(config['seed'])]
            cfg = {'common_config':grid['revised_common_config'],'paper_spec_math':grid['paper_spec_math'],
                'revised_v1':grid['revised_v1_contract'],'optimizer_defaults':grid['optimizer_defaults'],
                'initialization_reference':{**anchor,'full_model_sha256':anchor['full_A3_model_sha256']}}
            identity={'line':'C','data_protocol':'B','dataset':config['dataset'],'seed':config['seed'],
                      'method':'revised_pdpl_v1','replicate':rep}
            records.append(revised_replicate(directory,identity,cfg,warm,data,check))
        else:
            identity={'method':config['implementation_method_id'],'replicate':rep,'dataset':config['dataset'],
                      'seed':config['seed'],'line':config['protocol']}
            records.append(_replicate(directory,identity,grid['common_config'],data.train,data.valid,check))
        if method=='A2':
            _, source=source_trace(job,grid_sha,data.train,data.original_indices)
            check(rep+':same_replicate_trace',file_sha256(directory/'sampling_trajectory.jsonl')==source['trajectory_sha256'])
    if method=='Revised_v1':
        from pdpl_frd.revised_v1_grid_gates import _equal_pair as revised_equal
        maximum = revised_equal(pair,records,check)
    else:
        maximum = _equal_pair(pair,method in ('M1','B2'),records,check)
    bindings = {}
    for rep in REPS:
        directory=pair/rep
        bindings[rep]={'replicate':rep,'completion_sha256':file_sha256(directory/'completion.json'),
            'sampling_trajectory_sha256':file_sha256(directory/'sampling_trajectory.jsonl'),
            'access_sidecar_sha256':file_sha256(pair/('access_'+rep+'.json'))}
    result={'status':'PASS' if checks and all(c['passed'] for c in checks) and maximum==0.0 else 'FAIL',
        'configuration_id':configuration_id,'grid_sha256':grid_sha,'runner_package_sha256':package_sha,
        'full_steps_per_replicate':1000,'max_abs_validation_logit_diff':maximum,
        'checks':checks,'replicate_bindings':bindings,'test_exported':False,'hidden_U_audit_performed':False}
    write_new(pair/'pair_gate.json',result)
    if result['status']!='PASS':
        raise ValueError('Pair gate failed; stop without other configurations')
    return result

def run_all(package_sha):
    grid,_=load_grid()
    load_execution([j['job_id'] for j in grid['trajectories']],package_sha)
    for config in grid['configurations']:
        for job_id in config['replicate_jobs']:
            # Each duplicate uses a new process; no in-process RNG/model carryover.
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'run-one',
                            '--job-id',job_id,'--package-sha256',package_sha],check=True)
        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'gate-pair',
                        '--configuration-id',config['configuration_id'],'--package-sha256',package_sha],check=True)
    return {'status':'ALL_72_COMPLETE_AND_36_GATES_PASS_TEST_STILL_UNAUTHORIZED'}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('plan','verify-preparation','run-one','gate-pair','run-all'))
    parser.add_argument('--job-id')
    parser.add_argument('--configuration-id')
    parser.add_argument('--package-sha256')
    args=parser.parse_args()
    if args.command in ('plan','verify-preparation'):
        grid,sha=load_grid()
        sources=verify_sources(grid)
        if args.command=='verify-preparation':
            index=json.loads(checked(grid['mask_input_index']))
            for manifest in index['inputs'].values():
                checked(manifest['input_manifest'])
                for entry in manifest['files'].values(): checked(entry)
        result={'status':'CPU_PREPARATION_ONLY','configurations':36,'trajectories':72,
            'grid_sha256':sha,'immutable_source_files':len(sources['source_files']),
            'training_authorized':False,'GPU_USED':False,'test_files_read':0}
    elif args.command=='run-one': result=run_one(args.job_id,args.package_sha256)
    elif args.command=='gate-pair': result=gate_pair(args.configuration_id,args.package_sha256)
    else: result=run_all(args.package_sha256)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        if _EXECUTION_STARTED and not (ROOT/'RUN_STOP.json').exists():
            try:
                write_new(ROOT/'RUN_STOP.json',{'status':'STOP','type':type(exc).__name__,'message':str(exc),
                    'action':'NO_AUTOMATIC_RETRY_OR_OTHER_CONFIGURATION','test_exported':False})
            except Exception:
                pass
        print(json.dumps({'status':'STOPPED','error_type':type(exc).__name__,'message':str(exc)},ensure_ascii=False))
        raise SystemExit(2)
