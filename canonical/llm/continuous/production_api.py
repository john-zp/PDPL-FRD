"""Approved frozen API phases with one new cache, bounded budget and no old writes."""
from __future__ import annotations
import argparse
from contextlib import ExitStack, closing
from dataclasses import asdict
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
import production_core as c

PHASES = {'M4_validation': ('M4', {'valid', 'validation'}),
          'FEW_SHOT_validation': ('FEW_SHOT', {'valid', 'validation'}),
          'M3_test': ('M3', {'test'}), 'M4_test': ('M4', {'test'}),
          'FEW_SHOT_test': ('FEW_SHOT', {'test'})}


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def bind_file(path, expected, code):
    c.require(c.file_sha(path) == expected, code)


def load_adapter(contract):
    path = Path(contract['adapter_path'])
    bind_file(path, contract['adapter_sha256'], 'FROZEN_ADAPTER_CHANGED')
    for relative, expected in contract['adapter_tree_sha256'].items():
        c.require(not Path(relative).is_absolute() and '..' not in Path(relative).parts, 'SOURCE_PATH_ESCAPE')
        bind_file(path.parent / relative, expected, 'FROZEN_HELPER_OR_PROMPT_CHANGED')
    c.require('frozen_sources.json' in contract['adapter_tree_sha256'], 'FROZEN_SOURCE_MANIFEST_REQUIRED')
    for name in ('cue_system.txt', 'zero_shot_system.txt', 'fewshot_system_v1.txt', 'cue_schema.json', 'zero_shot_schema.json'):
        c.require('prompts/' + name in contract['adapter_tree_sha256'], 'PROMPT_BINDING_MISSING')
    old = sys.dont_write_bytecode; sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location('continuous_frozen_api', path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        flash, acceptance = module.frozen_helpers()
    finally:
        sys.dont_write_bytecode = old
    classify = lambda raw, status, payload, role: acceptance.classify_response(raw, status, payload, role, flash)
    return module, classify


def load_phase(contract_path, plan_path, phase):
    c.require(phase in PHASES, 'PHASE_NOT_AUTHORIZED')
    contract = read(contract_path)
    c.require(contract['version'] == 1 and contract['endpoint'] == 'https://api.deepseek.com/responses'
              and contract['requested_model'] == 'deepseek-flash', 'CONTRACT_SCOPE')
    c.require(contract['authorization']['continuous_all_original_validation_and_once_gated_test'] is True
              and contract['authorization']['maximum_concurrency'] == 8, 'CONTINUOUS_AUTHORIZATION_REQUIRED')
    c.budget_contract(contract['budget'])
    adapter, classify = load_adapter(contract)
    if phase.endswith('_test'):
        # No test input is opened until the independent controller's release and
        # every original selection/threshold gate have passed their exact hashes.
        release = read(contract['test_release_path'])
        c.require(release['contract_sha256'] == c.file_sha(contract_path), 'TEST_RELEASE_CONTRACT_CHANGED')
        c.require(Path(release['plan_path']).resolve() == Path(contract['test_plan_path']).resolve()
                  == Path(plan_path).resolve(), 'TEST_PLAN_PATH_CHANGED')
        bind_file(plan_path, release['plan_sha256'], 'TEST_PLAN_CHANGED')
        release_gates = {str(Path(x['path']).resolve()): x['sha256'] for x in release['gate_bindings']}
        c.require(release_gates, 'TEST_RELEASE_GATES_MISSING')
        for path, digest in release_gates.items():
            bind_file(path, digest, 'TEST_RELEASE_GATE_CHANGED')
    else:
        c.require(Path(plan_path).resolve() == Path(contract['original_plan_path']).resolve(), 'DEVELOPMENT_PLAN_PATH_CHANGED')
        bind_file(plan_path, contract['original_plan_sha256'], 'ORIGINAL_PLAN_CHANGED')
        release_gates = {}
    plan = read(plan_path)
    c.require(plan['batch_id'] == contract['batch_id'] and plan.get('requested_model', 'deepseek-flash') == 'deepseek-flash', 'PLAN_IDENTITY_CHANGED')
    c.require(Path(plan['output_root']).resolve() == Path(contract['output_root']).resolve(), 'OUTPUT_ROOT_CHANGED')
    expected_method, allowed_splits = PHASES[phase]
    jobs = [(index, job) for index, job in enumerate(plan['jobs']) if job['phase'] == phase]
    c.require(len(jobs) == (24 if expected_method == 'FEW_SHOT' else 2), 'FROZEN_JOB_COUNT_CHANGED')
    c.require(len({adapter.job_id(j) for _, j in jobs}) == len(jobs), 'DUPLICATE_JOB')
    for _, job in jobs:
        c.require(job['method'] == expected_method and job['split'] in allowed_splits, 'PHASE_JOB_SCOPE_CHANGED')
        if job['split'] == 'test':
            gate = job.get('gate', {})
            c.require(release_gates.get(str(Path(gate.get('path', '')).resolve())) == gate.get('sha256'), 'JOB_GATE_NOT_RELEASED')
            adapter.check_gate(job)
    binding = {'contract_sha256': c.file_sha(contract_path), 'endpoint': contract['endpoint'],
               'requested_model': contract['requested_model'], 'batch_id': contract['batch_id'],
               'adapter_sha256': contract['adapter_sha256'], 'budget': contract['budget'],
               'original_cache_path': contract['original_cache_path']}
    return contract, plan, jobs, adapter, classify, binding


def task_for(adapter, plan, job_index, job, row_index, row):
    payload = adapter.render_payload(job['method'], row['text'], job.get('examples'))
    key = adapter.sha(adapter.canonical([plan['batch_id'], job['method'], payload]))
    task = c.Task(key, payload, 'cue' if job['method'] == 'M3' else 'zero_shot', job['method'], job['dataset'],
                  job['split'], job_index, row_index, row['sample_id'], job['phase'] + '::' + str(job_index))
    task.validate()
    return task


def lock_old_source(stack, source):
    c.require(os.name == 'posix', 'PRODUCTION_ADOPTION_LINUX_ONLY')
    import fcntl
    lock_path = Path(source).parent / 'coordinator.lock'
    c.require(lock_path.is_file(), 'SOURCE_COORDINATOR_LOCK_MISSING')
    handle = stack.enter_context(lock_path.open('rb'))
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('SOURCE_PILOT_STILL_RUNNING_DO_NOT_ADOPT') from None


def adopt_pilots(store, contract, adapter, classify):
    """Import only verified completed responses, once, without touching old DBs."""
    bind_file(contract['original_plan_path'], contract['original_plan_sha256'], 'ORIGINAL_PLAN_CHANGED')
    plan = read(contract['original_plan_path'])
    loaded_rows = {}
    with store.connect() as db:
        db.execute('CREATE TABLE IF NOT EXISTS adoptions(source_sha TEXT PRIMARY KEY,receipt TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS inherited_sources(cache_key TEXT PRIMARY KEY,source_path TEXT,source_sha TEXT,source_result_sha TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS occurrences(phase TEXT,job_index INTEGER,row_index INTEGER,sample_id TEXT,cache_key TEXT,PRIMARY KEY(phase,job_index,row_index))')
    receipts = []
    with ExitStack() as locks:
        for source in contract['adopted_shards']:
            path = Path(source['path']).resolve()
            bind_file(path, source['sha256'], 'SOURCE_PILOT_SHA_CHANGED')
            lock_old_source(locks, path)
            bind_file(path, source['sha256'], 'LOCKED_SOURCE_PILOT_SHA_CHANGED')
        for source in contract['adopted_shards']:
            path = Path(source['path']).resolve()
            with store.connect() as db:
                exists = db.execute('SELECT receipt FROM adoptions WHERE source_sha=?', (source['sha256'],)).fetchone()
            if exists:
                receipts.append(json.loads(exists[0])); continue
            with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as old:
                old.row_factory = sqlite3.Row
                all_tasks = [dict(x) for x in old.execute('SELECT * FROM tasks ORDER BY rowid')]
                c.require(all(x['state'] in ('PENDING', 'FINAL') for x in all_tasks), 'UNRESOLVED_SOURCE_POST_NOT_IMPORTED')
                c.require(old.execute("SELECT count(*) FROM attempts a JOIN tasks t USING(cache_key) WHERE t.state='PENDING'").fetchone()[0] == 0,
                          'PENDING_SOURCE_HAS_ATTEMPT_NOT_IMPORTED')
                selected = [x for x in all_tasks if x['state'] == 'FINAL']
                c.require(selected and all(json.loads(x['result'])['status'] == 'COMPLETED_VALID' for x in selected), 'SOURCE_FINAL_NOT_VALID')
                c.require(len(selected) == source['expected_valid_rows'], 'PILOT_FINAL_COUNT_CHANGED')
                keys = {x['cache_key'] for x in selected}
                attempts = [dict(x) for x in old.execute('SELECT * FROM attempts ORDER BY started_at') if x['cache_key'] in keys]
            prefix = source['sha256'][:16] + ':'
            normalized = []
            for row in selected:
                previous = c.Task(**json.loads(row['task_json']))
                ji, ri = previous.job_index, previous.row_index
                job = plan['jobs'][ji]
                c.require(job['method'] in ('M4', 'FEW_SHOT') and job['split'] in ('valid', 'validation'), 'PILOT_SCOPE_CHANGED')
                if ji not in loaded_rows:
                    loaded_rows[ji] = adapter.bound_rows(job['input'])
                expected = task_for(adapter, plan, ji, job, ri, loaded_rows[ji][ri])
                c.require(expected.cache_key == row['cache_key'] and expected.payload == previous.payload and expected.sample_id == previous.sample_id,
                          'PILOT_PAYLOAD_OR_ROW_CHANGED')
                final = next(a for a in attempts if a['attempt_id'] == row['active_attempt'])
                receipt = read(final['receipt_path'])
                raw_path = Path(final['receipt_path']).parent / 'response.bin'
                bind_file(raw_path, receipt['response_sha256'], 'PILOT_RAW_CHANGED')
                accepted = classify(raw_path.read_bytes(), receipt['http_status'], expected.payload, expected.role)
                c.require(c.canonical(c.legacy_result(accepted)).decode() == row['result'] and not accepted['queue_stop'], 'PILOT_FROZEN_REPARSE_CHANGED')
                normalized.append((row, expected))
            charges = []
            for attempt in attempts:
                if attempt['client_id'] is None:
                    continue
                c.require(attempt['state'] in ('FINAL', 'REJECTED_429'), 'PILOT_ATTEMPT_NOT_RECONCILED')
                receipt = read(attempt['receipt_path'])
                raw_path = Path(attempt['receipt_path']).parent / 'response.bin'
                bind_file(raw_path, receipt['response_sha256'], 'PILOT_ATTEMPT_RAW_CHANGED')
                reserve = 1048576 * 300 + 64 * 1200
                try:
                    usage = json.loads(raw_path.read_bytes())['usage']
                    inputs, outputs, total = (usage[k] for k in ('input_tokens', 'output_tokens', 'total_tokens'))
                    cached = (usage.get('input_tokens_details') or {}).get('cached_tokens', 0)
                    c.require(all(type(v) is int and v >= 0 for v in (inputs, outputs, total, cached))
                              and total == inputs + outputs and cached <= inputs <= 1048576 and outputs <= 64, 'PILOT_USAGE_BOUND')
                    cost = (inputs-cached)*300 + cached*6 + outputs*1200
                    charge = (cost, 'SETTLED', inputs, outputs, cached)
                except Exception:
                    c.require(receipt['http_status'] == 429, 'UNKNOWN_SUCCESSFUL_PILOT_COST_REQUIRES_REVIEW')
                    charge = (None, 'UNKNOWN_HELD', None, None, None)
                charges.append((attempt, reserve, charge))
            adopted = {'source_path': str(path), 'source_sha256': source['sha256'], 'valid_rows': len(selected),
                       'ignored_never_submitted_pending_rows': sum(x['state'] == 'PENDING' for x in all_tasks),
                       'charged_post_attempts': len(charges), 'created_at_utc': c.utc()}
            with store.connect() as db:
                db.execute('BEGIN IMMEDIATE')
                for row, task in normalized:
                    c.require(db.execute('SELECT 1 FROM tasks WHERE cache_key=?', (task.cache_key,)).fetchone() is None, 'PILOT_SHARDS_OVERLAP')
                    db.execute('INSERT INTO tasks(cache_key,stage_id,task_json,identity_sha,state,result,response_id,active_attempt) VALUES(?,?,?,?,?,?,?,?)',
                               (task.cache_key, task.stage_id, c.canonical(asdict(task)).decode(), c.sha(c.canonical([contract['endpoint'],task.payload])),
                                'FINAL', row['result'], row['response_id'], prefix+row['active_attempt']))
                    db.execute('INSERT INTO inherited_sources VALUES(?,?,?,?)',
                               (task.cache_key, str(path), source['sha256'], c.sha(row['result'].encode())))
                for attempt in attempts:
                    db.execute('INSERT INTO attempts(attempt_id,cache_key,client_id,state,started_at,finished_at,http_status,elapsed_s,receipt_path,error) VALUES(?,?,?,?,?,?,?,?,?,?)',
                               (prefix+attempt['attempt_id'],attempt['cache_key'],attempt['client_id'],attempt['state'],attempt['started_at'],attempt['finished_at'],
                                attempt['http_status'],attempt['elapsed_s'],attempt['receipt_path'],attempt['error']))
                for attempt, reserve, (cost,status,inputs,outputs,cached) in charges:
                    db.execute('INSERT INTO budget_reservations VALUES(?,?,?,?,?,?,?,?,?,?)',
                               (prefix+attempt['attempt_id'],attempt['cache_key'],reserve,cost,status,inputs,outputs,cached,1048576,64))
                committed = db.execute('SELECT COALESCE(sum(COALESCE(settled_nano_usd,reserved_nano_usd)),0) FROM budget_reservations').fetchone()[0]
                c.require(committed <= int(contract['budget']['ceiling_usd'] * c.NANO_USD), 'INHERITED_BUDGET_ALREADY_EXHAUSTED')
                db.execute('INSERT INTO adoptions VALUES(?,?)', (source['sha256'],c.canonical(adopted).decode()))
            receipts.append(adopted)
    c.write_json(store.root/'pilot_adoption.json', {'sources': receipts, 'legacy_cache_modified': False})
    return receipts


def register_task(store, task, phase):
    """A repeated exact payload shares its response, while every row is retained."""
    task.validate()
    with store.connect() as db:
        found = db.execute('SELECT * FROM tasks WHERE cache_key=?', (task.cache_key,)).fetchone()
    if found is None and store.binding.get('original_cache_path'):
        source = Path(store.binding['original_cache_path']).resolve()
        with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as legacy:
            old = legacy.execute('SELECT state,result,response_id FROM results WHERE cache_key=?',(task.cache_key,)).fetchone()
            if old:
                identity = legacy.execute("SELECT value FROM metadata WHERE name='model_identity'").fetchone()
                batch = legacy.execute("SELECT value FROM metadata WHERE name='batch_id'").fetchone()
                c.require(identity and batch and json.loads(batch[0])==store.binding['batch_id']
                          and json.loads(identity[0])['endpoint']==store.binding['endpoint']
                          and json.loads(identity[0])['requested_model']=='deepseek-flash','LEGACY_IDENTITY_CHANGED')
                c.require(old[0]=='FINAL' and json.loads(old[1])['status']=='COMPLETED_VALID','LEGACY_UNRESOLVED_REQUEST_NOT_RESENT')
        if old:
            with store.connect() as db:
                db.execute('BEGIN IMMEDIATE')
                db.execute('INSERT INTO tasks(cache_key,stage_id,task_json,identity_sha,state,result,response_id) VALUES(?,?,?,?,?,?,?)',
                           (task.cache_key,task.stage_id,c.canonical(asdict(task)).decode(),c.sha(c.canonical([store.binding['endpoint'],task.payload])),
                            'FINAL',old[1],old[2]))
                db.execute('INSERT INTO inherited_sources VALUES(?,?,?,?)',
                           (task.cache_key,str(source)+'#row:'+task.cache_key,c.sha(c.canonical(old)),c.sha(old[1].encode())))
                found=db.execute('SELECT * FROM tasks WHERE cache_key=?',(task.cache_key,)).fetchone()
    if found:
        old = c.Task(**json.loads(found['task_json']))
        c.require(old.payload == task.payload and old.method == task.method and old.role == task.role, 'EXACT_KEY_PAYLOAD_CONFLICT')
        c.require(found['state'] in ('PENDING','FINAL'), 'UNRESOLVED_REQUEST_NOT_RETRIED')
        if found['state'] == 'PENDING':
            c.require(old.stage_id == task.stage_id, 'EARLIER_JOB_NOT_FINISHED')
    else:
        store.add_tasks([task])
    with store.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        prior = db.execute('SELECT sample_id,cache_key FROM occurrences WHERE phase=? AND job_index=? AND row_index=?',
                           (phase,task.job_index,task.row_index)).fetchone()
        c.require(prior is None or tuple(prior) == (task.sample_id,task.cache_key), 'OUTPUT_OCCURRENCE_CHANGED')
        db.execute('INSERT OR IGNORE INTO occurrences VALUES(?,?,?,?,?)', (phase,task.job_index,task.row_index,task.sample_id,task.cache_key))


class ProductionGate:
    def __init__(self, contract, plan_path, plan_sha, jobs, adapter, store):
        self.contract, self.plan_path, self.plan_sha = contract, plan_path, plan_sha
        self.jobs, self.adapter, self.store = jobs, adapter, store
        self.lock, self.last = threading.Lock(), 0.0

    def __call__(self):
        cfg = self.contract['gate']
        c.require(os.name == 'posix', 'LIVE_LINUX_ONLY')
        script = cfg['controller_script_path']
        bind_file(script,cfg['controller_script_sha256'],'OLD_CONTROLLER_SOURCE_CHANGED')
        process = Path('/proc')/str(cfg['controller_pid'])
        command = process.joinpath('cmdline').read_bytes().replace(b'\x00',b' ').decode()
        state = process.joinpath('stat').read_text().split(') ',1)[1].split()[0]
        c.require(script in command and state in ('T','t'),'OLD_CONTROLLER_MUST_STAY_PAUSED')
        m3 = Path('/proc')/str(cfg['m3_pid'])
        m3_active=m3.exists() and m3.joinpath('stat').read_text().split(') ',1)[1].split()[0] not in ('Z','X')
        if m3_active:
            bind_file(cfg['m3_script_path'],cfg['m3_script_sha256'],'OLD_M3_SOURCE_CHANGED')
            command = m3.joinpath('cmdline').read_bytes().replace(b'\x00',b' ').decode()
            c.require(cfg['m3_script_path'] in command and 'M3_train_validation' in command,'OLD_M3_IDENTITY_CHANGED')
            c.require(m3.joinpath('stat').read_text().split(') ',1)[1].split()[0] not in ('T','t'),'OLD_M3_MUST_NOT_BE_PAUSED')
        else:
            completed = read(self.contract['initial_m3_completion_path'])
            c.require(completed['phase']=='M3_train_validation' and len(completed['outputs'])==4,'OLD_M3_EXIT_WITHOUT_COMPLETION')
            for output in completed['outputs']:
                bind_file(output['prediction_npz']['path'],output['prediction_npz']['sha256'],'OLD_M3_COMPLETION_CHANGED')
        with self.lock:
            now = time.time()
            if now-self.last < 15:
                return
            self.last = now
            bind_file(self.plan_path,self.plan_sha,'ACTIVE_PLAN_CHANGED')
            bind_file(self.contract['adapter_path'],self.contract['adapter_sha256'],'ACTIVE_ADAPTER_CHANGED')
            for relative,expected in self.contract['adapter_tree_sha256'].items():
                bind_file(Path(self.contract['adapter_path']).parent/relative,expected,'ACTIVE_FROZEN_SOURCE_CHANGED')
            for _,job in self.jobs:
                self.adapter.check_gate(job)
                bind_file(job['input']['path'],job['input']['sha256'],'ACTIVE_PHASE_INPUT_CHANGED')
            for source in self.contract['adopted_shards']:
                bind_file(source['path'],source['sha256'],'ADOPTED_SHARD_CHANGED')
            monitor=self.contract.get('m3_monitor')
            if m3_active and monitor:
                c.require(monitor['baseline_success_per_hour']>0 and 0<monitor['minimum_ratio']<1,'M3_BASELINE_REQUIRED')
                with closing(sqlite3.connect(Path(self.contract['original_cache_path']).resolve().as_uri()+'?mode=ro',uri=True)) as old:
                    count=old.execute("SELECT count(*) FROM results WHERE state='FINAL' AND json_extract(result,'$.status')='COMPLETED_VALID'").fetchone()[0]
                with self.store.connect() as db:
                    db.execute('BEGIN IMMEDIATE')
                    db.execute('INSERT INTO m3_samples VALUES(?,?)',(now,count))
                    before=db.execute('SELECT sampled_at,valid_count FROM m3_samples WHERE sampled_at<=? ORDER BY sampled_at DESC LIMIT 1',
                                      (now-monitor['window_seconds'],)).fetchone()
                    if before:
                        c.require(count>=before[1],'M3_COUNT_REGRESSED')
                        rate=(count-before[1])*3600/(now-before[0])
                        if now-before[0]>=monitor['minimum_window_seconds'] and rate<monitor['baseline_success_per_hour']*monitor['minimum_ratio']:
                            current=db.execute("SELECT value FROM metadata WHERE name='active_concurrency'").fetchone()
                            requested=db.execute("SELECT value FROM metadata WHERE name='recommended_concurrency'").fetchone()
                            changed=db.execute("SELECT value FROM metadata WHERE name='active_concurrency_since'").fetchone()
                            active=int(current[0]) if current else 8
                            recommended=int(requested[0]) if requested else active
                            stable_for=now-float(changed[0]) if changed else 0
                            if active>1 and recommended>=active and stable_for>=monitor['window_seconds']:
                                lower={8:4,4:2,2:1}[active]
                                evidence={'rate':rate,'baseline':monitor['baseline_success_per_hour'],'ratio':monitor['minimum_ratio'],
                                          'time':c.utc(),'from':active,'recommended':lower,'apply_at':'NEXT_JOB_BOUNDARY'}
                                db.execute('CREATE TABLE IF NOT EXISTS concurrency_adjustments(time REAL PRIMARY KEY,evidence TEXT NOT NULL)')
                                db.execute('INSERT INTO concurrency_adjustments VALUES(?,?)',(now,c.canonical(evidence).decode()))
                                db.execute("INSERT INTO metadata VALUES('recommended_concurrency',?) ON CONFLICT(name) DO UPDATE SET value=excluded.value",(str(lower),))


def output_phase(adapter, plan, phase, summaries):
    """Same final JSON construction as unchanged api_generate._generate."""
    root = Path(plan['output_root'])
    adapter.write_json(root/(phase+'_outputs.json'), {'phase':phase,'requested_model':adapter.MODEL,
                       'model_identity':adapter.IDENTITY,'outputs':summaries})
    if phase == 'M3_test':
        adapter.require(all(out['method']=='M3' and out['split']=='test' for out in summaries),'M3_TEST_SCOPE')
        selections = {out['selection_sha256'] for out in summaries}
        adapter.require(len(selections)==1,'M3_SELECTION_BINDING_MISMATCH')
        adapter.write_json(plan['test_cues_manifest_path'], {'selection_sha256':selections.pop(),'requested_model':adapter.MODEL,
                           'prompt_version':adapter.PROMPT_VERSION['M3'],'prompt_sha256':adapter.file_sha(adapter.HERE/'prompts/cue_system.txt'),
                           'datasets':{out['dataset']:out['prediction_npz'] for out in summaries}})


def execute(contract_path, plan_path, phase, concurrency, dry_run=False, transport_factory=None):
    contract, plan, jobs, adapter, classify, binding = load_phase(contract_path,plan_path,phase)
    c.require(concurrency in (1,2,4,8),'MAXIMUM_EIGHT_WORKERS')
    completion_path=Path(contract['store_root'])/(phase+'_completion.json')
    if completion_path.exists():
        completed=read(completion_path)
        c.require(completed['contract_sha256']==c.file_sha(contract_path) and completed['plan_sha256']==c.file_sha(plan_path)
                  and completed['phase']==phase and completed['status']=='PHASE_COMPLETE','COMPLETION_BINDING_CHANGED')
        output_manifest=Path(plan['output_root'])/(phase+'_outputs.json')
        bind_file(output_manifest,completed['outputs_manifest_sha256'],'COMPLETED_PHASE_MANIFEST_CHANGED')
        for output in read(output_manifest)['outputs']:
            for field in ('prediction_npz','metadata'):
                bind_file(output[field]['path'],output[field]['sha256'],'COMPLETED_PHASE_OUTPUT_CHANGED')
        return {**completed,'reused_completed_phase':True,'api_requests':0}
    if dry_run:
        count=0
        for _,job in jobs:
            adapter.check_gate(job)
            count += len(adapter.bound_rows(job['input']))
        return {'status':'DRY_RUN_PASS','phase':phase,'jobs':len(jobs),'rows':count,'api_requests':0}
    store = c.Store(contract['store_root'],binding)
    try:
        adopt_pilots(store,contract,adapter,classify)
        store.recover(classify)
        gate=ProductionGate(contract,plan_path,c.file_sha(plan_path),jobs,adapter,store)
        gate()
        summaries=[]
        for index,job in jobs:
            gate_fields=adapter.check_gate(job)
            rows=adapter.bound_rows(job['input'])
            tasks=[task_for(adapter,plan,index,job,i,row) for i,row in enumerate(rows)]
            for task in tasks:
                register_task(store,task,phase)
            keys=list(dict.fromkeys(task.cache_key for task in tasks))
            with store.connect() as db:
                pending=[]
                for key in keys:
                    row=db.execute('SELECT state,task_json,result FROM tasks WHERE cache_key=?',(key,)).fetchone()
                    if row['state']=='PENDING':
                        pending.append(c.Task(**json.loads(row['task_json'])))
                    else:
                        c.require(row['state']=='FINAL' and json.loads(row['result'])['status']=='COMPLETED_VALID','JOB_REQUEST_NOT_VALID')
            if pending:
                network = transport_factory or (lambda:c.ReusableHTTPS(os.environ.get('DEEPSEEK_API_KEY'),contract['endpoint']))
                with store.connect() as db:
                    db.execute('BEGIN IMMEDIATE')
                    recommendation=db.execute("SELECT value FROM metadata WHERE name='recommended_concurrency'").fetchone()
                    effective=min(concurrency,int(recommendation[0])) if recommendation else concurrency
                    c.require(effective in (1,2,4,8),'INVALID_ADAPTIVE_CONCURRENCY')
                    prior=db.execute("SELECT value FROM metadata WHERE name='active_concurrency'").fetchone()
                    if prior is None or int(prior[0])!=effective:
                        db.execute("INSERT INTO metadata VALUES('active_concurrency_since',?) ON CONFLICT(name) DO UPDATE SET value=excluded.value",(str(time.time()),))
                    db.execute("INSERT INTO metadata VALUES('active_concurrency',?) ON CONFLICT(name) DO UPDATE SET value=excluded.value",(str(effective),))
                result=c.run_stage(store,pending,effective,classify,network,gate)
                c.write_json(store.root/('job_'+c.sha(c.canonical([phase,index]))[:20]+'_execution.json'),result)
                c.require(not result['stopped'] and not result['errors'],'API_JOB_STOPPED_CHECK_PRESERVED_RECEIPTS')
            with store.connect() as db:
                results=[]
                for task in tasks:
                    cached=db.execute('SELECT state,result FROM tasks WHERE cache_key=?',(task.cache_key,)).fetchone()
                    c.require(cached['state']=='FINAL','JOB_NOT_COMPLETE')
                    value=json.loads(cached['result'])
                    c.require(value['status']=='COMPLETED_VALID','JOB_INVALID_RESPONSE_REQUIRES_REVIEW')
                    results.append(value)
            summaries.append(adapter.output_job(Path(plan['output_root']),job,rows,results,gate_fields))
            adapter.aggregate_progress(store.root,phase,adapter.job_id(job),len(rows),len(rows),'JOB_COMPLETE')
        output_phase(adapter,plan,phase,summaries)
        done={'status':'PHASE_COMPLETE','phase':phase,'jobs':len(jobs),'rows':sum(x['rows'] for x in summaries),
              'outputs_manifest_sha256':c.file_sha(Path(plan['output_root'])/(phase+'_outputs.json')),'budget':store.budget_summary(),
              'contract_sha256':c.file_sha(contract_path),'plan_sha256':c.file_sha(plan_path)}
        c.write_json(completion_path,done)
        return done
    finally:
        store.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--contract',required=True); parser.add_argument('--plan',required=True)
    parser.add_argument('--phase',required=True,choices=sorted(PHASES))
    parser.add_argument('--concurrency',type=int,default=8); parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    print(json.dumps(execute(args.contract,args.plan,args.phase,args.concurrency,args.dry_run),ensure_ascii=False))


if __name__=='__main__':
    main()
