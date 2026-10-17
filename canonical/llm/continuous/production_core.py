"""Independent production transaction engine; invoked only by production_api.

Successful records retain the legacy cache key/result schema. Only the phase
entry point may authorize development or released test jobs from a frozen plan.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, closing
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
import hashlib
import http.client
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import ssl
import sys
import threading
import time
import uuid

DEFAULT_BUDGET = {'ceiling_usd': 10, 'input_uncached_usd_per_million': 0.30,
                  'input_cached_usd_per_million': 0.006,
                  'output_usd_per_million': 1.20, 'max_input_token_bound': 1048576}
NANO_USD = 1_000_000_000


def budget_contract(value):
    require(type(value) is dict, 'BUDGET_CONTRACT_REQUIRED')
    require(Decimal('0') < Decimal(str(value['ceiling_usd'])) <= Decimal('10'), 'BUDGET_CEILING_SCOPE')
    require(Decimal(str(value['input_uncached_usd_per_million'])) == Decimal('0.30') and
            Decimal(str(value['output_usd_per_million'])) == Decimal('1.20') and
            Decimal(str(value['input_cached_usd_per_million'])) == Decimal('0.006'), 'BUDGET_RATE_CHANGED')
    require(value['max_input_token_bound'] == 1048576, 'DOCUMENTED_CONTEXT_BOUND_REQUIRED')
    return dict(value)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return sha(Path(path).read_bytes())


def require(condition, code):
    if not condition:
        raise RuntimeError(code)


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_exact(path, data):
    """Durable no-overwrite publication, including the containing directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, 'EXISTING_OUTPUT_DIFFERS')
        return
    temporary = path.with_name(path.name + '.pending-' + uuid.uuid4().hex)
    with temporary.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            require(path.read_bytes() == data, 'EXISTING_OUTPUT_DIFFERS')
        if os.name == 'posix':
            fd = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    write_exact(path, canonical(value) + b'\n')


@dataclass(frozen=True)
class Task:
    cache_key: str
    payload: dict
    role: str
    method: str
    dataset: str
    split: str
    job_index: int
    row_index: int
    sample_id: str
    stage_id: str

    def validate(self):
        require(self.method in ('M3', 'M4', 'FEW_SHOT'), 'METHOD_SCOPE')
        require(self.split in ('validation', 'valid', 'test'), 'PRODUCTION_PHASE_SCOPE')
        require(self.method != 'M3' or self.split == 'test', 'ACTIVE_M3_DEVELOPMENT_OWNERSHIP_PRESERVED')
        require(self.role == ('cue' if self.method == 'M3' else 'zero_shot'), 'ROLE_CHANGED')
        require(self.payload.get('model') == 'deepseek-flash', 'MODEL_CHANGED')
        require(len(self.cache_key) == 64 and all(c in '0123456789abcdef' for c in self.cache_key), 'INVALID_CACHE_KEY')


@dataclass(frozen=True)
class Response:
    status: int
    raw: bytes
    headers: dict
    elapsed_s: float
    connection_reused: bool | None = None


class PreSendFailure(RuntimeError):
    """TLS connection failed before POST was attempted."""


class AmbiguousTransport(RuntimeError):
    """A POST may have reached the service: never automatically resend."""


class ReusableHTTPS:
    def __init__(self, key, endpoint='https://api.deepseek.com/responses'):
        require(endpoint == 'https://api.deepseek.com/responses', 'ENDPOINT_CHANGED')
        require(bool(key), 'API_KEY_MISSING')
        self.key = key
        self.connection = None
        self.context = ssl.create_default_context()
        self.connection_posts = 0

    def prepare(self):
        if self.connection is not None and self.connection.sock is not None:
            return
        self.close()
        self.connection = http.client.HTTPSConnection('api.deepseek.com', timeout=45, context=self.context)
        self.connection_posts = 0
        try:
            self.connection.connect()
        except Exception as exc:
            self.close()
            raise PreSendFailure(type(exc).__name__) from None

    def send(self, payload, client_id):
        require(self.connection is not None and self.connection.sock is not None, 'PREPARE_REQUIRED')
        started = time.monotonic()
        reused = self.connection_posts > 0
        self.connection_posts += 1
        try:
            self.connection.request('POST', '/responses', body=canonical(payload), headers={
                'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json',
                'Accept': 'application/json', 'X-Client-Request-Id': client_id})
            response = self.connection.getresponse()
            raw = response.read()
            # Only nonsecret operational response headers are persisted.
            headers = {k.lower(): v for k, v in response.getheaders()
                       if k.lower() in ('retry-after', 'x-request-id', 'request-id', 'date')}
            return Response(response.status, raw, headers, time.monotonic() - started, reused)
        except Exception as exc:
            self.close()
            raise AmbiguousTransport(type(exc).__name__) from None

    def close(self):
        if self.connection is not None:
            self.connection.close()
        self.connection = None


class Store:
    """One coordinator owns a lock; worker mutations use independent transactions."""
    def __init__(self, root, binding):
        self.budget = budget_contract(binding.get('budget', DEFAULT_BUDGET))
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = (self.root / 'coordinator.lock').open('a+b')
        try:
            if os.name == 'posix':
                import fcntl
                fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                import msvcrt
                self.lock.seek(0)
                if not self.lock.read(1):
                    self.lock.write(b'0'); self.lock.flush()
                self.lock.seek(0)
                msvcrt.locking(self.lock.fileno(), msvcrt.LK_NBLCK, 1)
        except Exception:
            self.lock.close()
            raise RuntimeError('ANOTHER_COORDINATOR_RUNNING') from None
        self.path = self.root / 'trial_results.sqlite'
        self.binding = binding
        with self.connect() as db:
            db.executescript('''
              CREATE TABLE IF NOT EXISTS metadata(name TEXT PRIMARY KEY,value TEXT NOT NULL);
              CREATE TABLE IF NOT EXISTS tasks(
                cache_key TEXT PRIMARY KEY,stage_id TEXT NOT NULL,task_json TEXT NOT NULL,
                identity_sha TEXT UNIQUE NOT NULL,state TEXT NOT NULL,owner TEXT,
                result TEXT,response_id TEXT UNIQUE,active_attempt TEXT,error TEXT);
              CREATE TABLE IF NOT EXISTS attempts(
                attempt_id TEXT PRIMARY KEY,cache_key TEXT NOT NULL,client_id TEXT,
                state TEXT NOT NULL,started_at TEXT NOT NULL,finished_at TEXT,
                http_status INTEGER,elapsed_s REAL,receipt_path TEXT,error TEXT);
              CREATE TABLE IF NOT EXISTS budget_reservations(
                attempt_id TEXT PRIMARY KEY,cache_key TEXT NOT NULL,reserved_nano_usd INTEGER NOT NULL,
                settled_nano_usd INTEGER,state TEXT NOT NULL,input_tokens INTEGER,output_tokens INTEGER,cached_input_tokens INTEGER,
                input_token_bound INTEGER NOT NULL,output_token_bound INTEGER NOT NULL);
              CREATE TABLE IF NOT EXISTS m3_samples(
                sampled_at REAL PRIMARY KEY,valid_count INTEGER NOT NULL);
            ''')
            existing = db.execute("SELECT value FROM metadata WHERE name='binding'").fetchone()
            encoded = canonical(binding).decode()
            require(existing is None or existing[0] == encoded, 'SIDECAR_BINDING_CHANGED')
            db.execute("INSERT OR IGNORE INTO metadata VALUES('binding',?)", (encoded,))

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level='IMMEDIATE')
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA synchronous=FULL')
        db.execute('PRAGMA busy_timeout=30000')
        try:
            with db:
                yield db
        finally:
            db.close()

    def close(self):
        if not self.lock.closed:
            if os.name == 'nt':
                import msvcrt
                self.lock.seek(0); msvcrt.locking(self.lock.fileno(), msvcrt.LK_UNLCK, 1)
            self.lock.close()

    def add_tasks(self, tasks):
        for task in tasks:
            task.validate()
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            for task in tasks:
                encoded = canonical(asdict(task)).decode()
                identity = sha(canonical([self.binding.get('endpoint'), task.payload]))
                prior = db.execute('SELECT task_json FROM tasks WHERE cache_key=?', (task.cache_key,)).fetchone()
                require(prior is None or prior[0] == encoded, 'TASK_IDENTITY_CHANGED')
                db.execute('INSERT OR IGNORE INTO tasks(cache_key,stage_id,task_json,identity_sha,state) VALUES(?,?,?,?,?)',
                           (task.cache_key, task.stage_id, encoded, identity, 'PENDING'))
                actual = db.execute('SELECT task_json FROM tasks WHERE cache_key=?', (task.cache_key,)).fetchone()
                require(actual is not None and actual[0] == encoded, 'DUPLICATE_FULL_PAYLOAD')

    def claim(self, stage_id, owner):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT * FROM tasks WHERE stage_id=? AND state='PENDING' ORDER BY rowid LIMIT 1", (stage_id,)).fetchone()
            if row is None:
                return None
            updated = db.execute("UPDATE tasks SET state='CLAIMED',owner=? WHERE cache_key=? AND state='PENDING'", (owner, row['cache_key']))
            require(updated.rowcount == 1, 'CLAIM_CONFLICT')
            return Task(**json.loads(row['task_json']))

    def mark_sent(self, key, owner, attempt_id, client_id):
        now = utc()
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            require(db.execute("SELECT 1 FROM metadata WHERE name='budget_stop'").fetchone() is None, 'PERSISTENT_BUDGET_STOP')
            row = db.execute('SELECT task_json,state,owner FROM tasks WHERE cache_key=?', (key,)).fetchone()
            require(row and row['state'] == 'CLAIMED' and row['owner'] == owner, 'NOT_EXCLUSIVELY_CLAIMED')
            task = Task(**json.loads(row['task_json'])); task.validate()
            output_bound = task.payload['max_output_tokens']
            require(output_bound == (256 if task.method == 'M3' else 64), 'FROZEN_OUTPUT_BOUND_CHANGED')
            input_bound = self.budget['max_input_token_bound']
            reserve = input_bound * 300 + output_bound * 1200
            committed = db.execute('SELECT COALESCE(sum(COALESCE(settled_nano_usd,reserved_nano_usd)),0) FROM budget_reservations').fetchone()[0]
            ceiling = int(Decimal(str(self.budget['ceiling_usd'])) * NANO_USD)
            if committed + reserve > ceiling:
                reason = 'PUBLIC_PRICE_BUDGET_CAP_BEFORE_POST'
                db.execute("INSERT OR IGNORE INTO metadata VALUES('budget_stop',?)", (reason,))
                db.commit()
                raise RuntimeError(reason)
            db.execute('INSERT INTO budget_reservations(attempt_id,cache_key,reserved_nano_usd,state,input_token_bound,output_token_bound) VALUES(?,?,?,?,?,?)',
                       (attempt_id, key, reserve, 'RESERVED', input_bound, output_bound))
            write_json(self.root / 'attempts' / attempt_id / 'intent.json', {
                'cache_key': key, 'attempt_id': attempt_id, 'client_request_id': client_id,
                'started_at_utc': now, 'endpoint': self.binding.get('endpoint'),
                'public_price_reservation_nano_usd': reserve,
                'input_token_bound': input_bound, 'output_token_bound': output_bound})
            changed = db.execute("UPDATE tasks SET state='SENT',active_attempt=? WHERE cache_key=? AND owner=? AND state='CLAIMED'", (attempt_id, key, owner))
            require(changed.rowcount == 1, 'NOT_EXCLUSIVELY_CLAIMED')
            db.execute('INSERT INTO attempts(attempt_id,cache_key,client_id,state,started_at) VALUES(?,?,?,?,?)',
                       (attempt_id, key, client_id, 'SENT', now))

    def settle_budget(self, attempt_id, http_status, raw):
        problem = None
        try:
            usage = json.loads(raw).get('usage')
            require(type(usage) is dict, 'USAGE_MISSING')
            inputs, outputs, total = (usage[k] for k in ('input_tokens', 'output_tokens', 'total_tokens'))
            require(all(type(v) is int and v >= 0 for v in (inputs, outputs, total)) and total == inputs + outputs,
                    'USAGE_INVALID')
            cached = (usage.get('input_tokens_details') or {}).get('cached_tokens', 0)
            require(type(cached) is int and 0 <= cached <= inputs, 'CACHED_USAGE_INVALID')
        except Exception:
            problem = 'USAGE_MISSING_OR_INCONSISTENT'
            inputs = outputs = cached = None
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            reservation = db.execute('SELECT * FROM budget_reservations WHERE attempt_id=?', (attempt_id,)).fetchone()
            require(reservation is not None, 'BUDGET_RESERVATION_MISSING')
            if problem:
                require(reservation['settled_nano_usd'] is None, 'SETTLED_USAGE_CHANGED')
                db.execute("UPDATE budget_reservations SET state='UNKNOWN_HELD' WHERE attempt_id=?", (attempt_id,))
                halt = http_status != 429
                if halt:
                    db.execute("INSERT OR IGNORE INTO metadata VALUES('budget_stop',?)", (problem,))
                return {'status': 'UNKNOWN_HELD', 'halt': halt, 'reason': problem,
                        'held_nano_usd': reservation['reserved_nano_usd']}
            cost = (inputs - cached) * 300 + cached * 6 + outputs * 1200
            require(reservation['settled_nano_usd'] in (None, cost), 'SETTLED_USAGE_CHANGED')
            if reservation['settled_nano_usd'] is not None:
                require((reservation['input_tokens'], reservation['output_tokens'], reservation['cached_input_tokens']) == (inputs, outputs, cached), 'SETTLED_USAGE_CHANGED')
            breach = (inputs > reservation['input_token_bound'] or outputs > reservation['output_token_bound']
                      or cost > reservation['reserved_nano_usd'])
            state = 'BOUND_BREACH' if breach else 'SETTLED'
            db.execute('UPDATE budget_reservations SET state=?,settled_nano_usd=?,input_tokens=?,output_tokens=?,cached_input_tokens=? WHERE attempt_id=?',
                       (state, cost, inputs, outputs, cached, attempt_id))
            if breach:
                db.execute("INSERT OR IGNORE INTO metadata VALUES('budget_stop','USAGE_EXCEEDED_RESERVED_MODEL_BOUND')")
            return {'status': state, 'halt': breach, 'conservative_public_cost_nano_usd': cost}

    def budget_summary(self):
        with self.connect() as db:
            rows = [dict(r) for r in db.execute('SELECT * FROM budget_reservations ORDER BY attempt_id')]
            stop = db.execute("SELECT value FROM metadata WHERE name='budget_stop'").fetchone()
        settled = sum(r['settled_nano_usd'] or 0 for r in rows)
        held = sum(r['reserved_nano_usd'] for r in rows if r['settled_nano_usd'] is None)
        ceiling = int(Decimal(str(self.budget['ceiling_usd'])) * NANO_USD)
        return {'ceiling_usd': self.budget['ceiling_usd'], 'settled_public_peak_upper_usd': settled / NANO_USD,
                'active_or_unknown_reserved_usd': held / NANO_USD, 'uncommitted_public_budget_usd': (ceiling-settled-held) / NANO_USD,
                'reservation_count': len(rows), 'unknown_held_count': sum(r['state'] == 'UNKNOWN_HELD' for r in rows),
                'budget_stop': stop[0] if stop else None, 'actual_invoice_usd': None,
                'basis': 'PUBLIC_PEAK_CACHED_IF_REPORTED_OTHERWISE_UNCACHED_NOT_INVOICE', 'contract': self.budget,
                'legacy_serial_M3_cost': 'UNKNOWN_NOT_INCLUDED'}

    def record_response(self, key, owner, attempt_id, status, raw, headers, elapsed_s, connection_reused=None):
        base = self.root / 'attempts' / attempt_id
        write_exact(base / 'response.bin', raw)
        receipt = {'cache_key': key, 'attempt_id': attempt_id, 'http_status': status,
                   'response_sha256': sha(raw), 'response_bytes': len(raw), 'elapsed_s': elapsed_s,
                   'finished_at_utc': utc(), 'connection_reused': connection_reused,
                   'headers': {k: v for k, v in headers.items()
                      if k.lower() in ('retry-after', 'x-request-id', 'request-id', 'date')}}
        write_json(base / 'receipt.json', receipt)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT state,owner,active_attempt FROM tasks WHERE cache_key=?', (key,)).fetchone()
            require(row and tuple(row) == ('SENT', owner, attempt_id), 'RECEIPT_OWNER_CHANGED')
            db.execute("UPDATE attempts SET state='RESPONSE',finished_at=?,http_status=?,elapsed_s=?,receipt_path=? WHERE attempt_id=?", 
                       (receipt['finished_at_utc'], status, elapsed_s, str(base / 'receipt.json'), attempt_id))
        return receipt

    def finalize(self, key, owner, attempt_id, result, response_id):
        if self.binding.get('prior_shards'):
            prior_shards_check(self.binding['prior_shards'], [key], response_id)
        if self.binding.get('original_cache_path') and response_id:
            with closing(sqlite3.connect(Path(self.binding['original_cache_path']).resolve().as_uri() + '?mode=ro', uri=True)) as old:
                require(old.execute('SELECT 1 FROM results WHERE response_id=?', (response_id,)).fetchone() is None,
                        'PROVIDER_RESPONSE_ID_COLLIDES_WITH_ACTIVE_M3')
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            attempt = db.execute('SELECT state FROM attempts WHERE attempt_id=?', (attempt_id,)).fetchone()
            require(attempt and attempt[0] == 'RESPONSE', 'DURABLE_RESPONSE_REQUIRED')
            changed = db.execute("UPDATE tasks SET state='FINAL',result=?,response_id=?,owner=NULL WHERE cache_key=? AND owner=? AND active_attempt=? AND state='SENT'", 
                                 (canonical(result).decode(), response_id, key, owner, attempt_id))
            require(changed.rowcount == 1, 'FINAL_COMMIT_CONFLICT')
            db.execute("UPDATE attempts SET state='FINAL' WHERE attempt_id=?", (attempt_id,))

    def retry_rejected(self, key, owner, attempt_id):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT state,http_status FROM attempts WHERE attempt_id=?', (attempt_id,)).fetchone()
            require(row and tuple(row) == ('RESPONSE', 429), 'ONLY_EXPLICIT_429_RETRY')
            changed = db.execute("UPDATE tasks SET state='CLAIMED',active_attempt=NULL WHERE cache_key=? AND owner=? AND active_attempt=? AND state='SENT'", (key, owner, attempt_id))
            require(changed.rowcount == 1, 'RETRY_COMMIT_CONFLICT')
            db.execute("UPDATE attempts SET state='REJECTED_429' WHERE attempt_id=?", (attempt_id,))

    def record_pre_send(self, key, owner, error):
        attempt_id = uuid.uuid4().hex
        now = utc()
        write_json(self.root / 'attempts' / attempt_id / 'receipt.json', {
            'cache_key': key, 'attempt_id': attempt_id, 'state': 'PRE_SEND_FAILURE',
            'finished_at_utc': now, 'error': error, 'post_attempted': False})
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT state,owner FROM tasks WHERE cache_key=?', (key,)).fetchone()
            require(row and tuple(row) == ('CLAIMED', owner), 'PRE_SEND_OWNER_CHANGED')
            db.execute('INSERT INTO attempts(attempt_id,cache_key,state,started_at,finished_at,error) VALUES(?,?,?,?,?,?)',
                       (attempt_id, key, 'PRE_SEND_FAILURE', now, now, error))

    def fail(self, key, owner, error, ambiguous=False):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            changed = db.execute("UPDATE tasks SET state=?,error=? WHERE cache_key=? AND owner=? AND state IN ('CLAIMED','SENT')", 
                                 ('AMBIGUOUS' if ambiguous else 'BLOCKED', error, key, owner))
            require(changed.rowcount == 1, 'FAILURE_OWNER_CHANGED')
            if ambiguous:
                db.execute("INSERT OR IGNORE INTO metadata VALUES('budget_stop',?)", ('AMBIGUOUS_POST_REQUIRES_REVIEW:' + error,))
                db.execute("UPDATE budget_reservations SET state='UNKNOWN_HELD' WHERE attempt_id=(SELECT active_attempt FROM tasks WHERE cache_key=?) AND settled_nano_usd IS NULL", (key,))

    def release_claim(self, key, owner):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            changed = db.execute("UPDATE tasks SET state='PENDING',owner=NULL WHERE cache_key=? AND state='CLAIMED' AND owner=? AND active_attempt IS NULL", (key, owner))
            require(changed.rowcount == 1, 'RELEASE_CLAIM_CONFLICT')

    def attempt_count(self, key):
        with self.connect() as db:
            return db.execute('SELECT count(*) FROM attempts WHERE cache_key=?', (key,)).fetchone()[0]

    def rows(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute('SELECT * FROM tasks ORDER BY rowid')]

    def counts(self, stage_id):
        with self.connect() as db:
            return dict(db.execute('SELECT state,count(*) FROM tasks WHERE stage_id=? GROUP BY state', (stage_id,)))

    def recover(self, parser):
        """Coordinator lock is held throughout. Unknown POSTs never become pending."""
        for row in self.rows():
            task = Task(**json.loads(row['task_json'])); task.validate()
            if row['state'] == 'CLAIMED':
                require(row['active_attempt'] is None, 'CLAIM_WITH_ACTIVE_ATTEMPT')
                with self.connect() as db:
                    db.execute("UPDATE tasks SET state='PENDING',owner=NULL WHERE cache_key=? AND state='CLAIMED'", (task.cache_key,))
            elif row['state'] == 'SENT':
                attempt_id = row['active_attempt']
                base = self.root / 'attempts' / attempt_id
                if not (base / 'receipt.json').exists():
                    self.fail(task.cache_key, row['owner'], 'SENT_WITHOUT_COMPLETE_RECEIPT_NOT_RESENT', ambiguous=True)
                    continue
                receipt = json.loads((base / 'receipt.json').read_text('utf-8'))
                raw = (base / 'response.bin').read_bytes()
                require(receipt['response_sha256'] == sha(raw), 'RECOVERY_RESPONSE_CHANGED')
                require(receipt['cache_key'] == task.cache_key and receipt['attempt_id'] == attempt_id, 'RECOVERY_BINDING_CHANGED')
                with self.connect() as db:
                    db.execute("UPDATE attempts SET state='RESPONSE',finished_at=?,http_status=?,elapsed_s=?,receipt_path=? WHERE attempt_id=? AND state='SENT'", 
                               (receipt['finished_at_utc'], receipt['http_status'], receipt['elapsed_s'], str(base / 'receipt.json'), attempt_id))
                self.settle_budget(attempt_id, receipt['http_status'], raw)
                if receipt['http_status'] == 429:
                    # Operator can inspect the complete rejection; recovery itself sends nothing.
                    self.fail(task.cache_key, row['owner'], 'RECOVERED_429_REQUIRES_STAGE_REVIEW')
                elif receipt['http_status'] >= 500:
                    self.fail(task.cache_key, row['owner'], 'RECOVERED_5XX_NOT_RESENT', ambiguous=True)
                else:
                    accepted = parser(raw, receipt['http_status'], task.payload, task.role)
                    self.finalize(task.cache_key, row['owner'], attempt_id, legacy_result(accepted), accepted.get('response_id'))


def legacy_result(accepted):
    return {'status': accepted['outcome'], 'scores': accepted['scores'],
            'returned_model': accepted['returned_model'], 'failure_code': accepted['failure_code'],
            'response_id': accepted['response_id']}


def retry_delay(headers, attempt):
    delay = min(30.0, 2.0 ** (attempt - 1))
    retry = headers.get('retry-after')
    if retry:
        try:
            delay = max(delay, float(retry))
        except (ValueError, TypeError):
            try:
                delay = max(delay, (parsedate_to_datetime(retry) - datetime.now(timezone.utc)).total_seconds())
            except Exception:
                pass
    return max(0.0, min(60.0, delay))


def run_stage(store, tasks, concurrency, parser, transport_factory, gate=lambda: None,
              max_attempts=3, sleep=time.sleep):
    require(concurrency in (1, 2, 4, 8), 'PRODUCTION_CONCURRENCY_SCOPE')
    require(1 <= max_attempts <= 3, 'RETRY_CAP_SCOPE')
    require(tasks, 'EMPTY_AUTHENTICATED_JOB')
    require(len({t.stage_id for t in tasks}) == 1, 'ONE_STAGE_ONLY')
    for task in tasks:
        task.validate()
    stage_id = tasks[0].stage_id
    store.add_tasks(tasks)
    require(store.budget_summary()['budget_stop'] is None, 'PERSISTENT_BUDGET_STOP')
    require(not any(r['state'] in ('SENT', 'CLAIMED', 'AMBIGUOUS', 'BLOCKED') for r in store.rows()), 'RECOVERY_OR_REVIEW_REQUIRED')
    require(not any(r['state'] == 'FINAL' and json.loads(r['result'])['status'] != 'COMPLETED_VALID'
                    for r in store.rows()), 'PRIOR_INVALID_FINAL_REQUIRES_REVIEW')
    completed_before = sum(r['stage_id'] == stage_id and r['state'] == 'FINAL' for r in store.rows())
    gate()
    stop = threading.Event()
    dispatch_lock = threading.Lock()
    errors = []
    error_lock = threading.Lock()
    started = time.monotonic()

    def request_stop():
        with dispatch_lock:
            stop.set()

    def worker():
        owner = uuid.uuid4().hex
        transport = transport_factory()
        try:
            while not stop.is_set():
                gate()
                task = store.claim(stage_id, owner)
                if task is None:
                    return
                try:
                    while store.attempt_count(task.cache_key) < max_attempts:
                        if stop.is_set():
                            store.release_claim(task.cache_key, owner)
                            break
                        gate()
                        try:
                            transport.prepare()
                        except PreSendFailure as exc:
                            store.record_pre_send(task.cache_key, owner, str(exc))
                            if store.attempt_count(task.cache_key) >= max_attempts:
                                store.fail(task.cache_key, owner, 'PRE_SEND_RETRY_LIMIT')
                                request_stop(); break
                            sleep(retry_delay({}, store.attempt_count(task.cache_key)))
                            continue
                        attempt_id, client_id = uuid.uuid4().hex, str(uuid.uuid4())
                        with dispatch_lock:
                            if stop.is_set():
                                store.release_claim(task.cache_key, owner)
                                break
                            store.mark_sent(task.cache_key, owner, attempt_id, client_id)
                        try:
                            response = transport.send(task.payload, client_id)
                        except Exception as exc:
                            # All exceptions after SENT have conservative uncertainty semantics.
                            store.fail(task.cache_key, owner, 'POST_UNCERTAIN_' + type(exc).__name__, ambiguous=True)
                            request_stop(); break
                        store.record_response(task.cache_key, owner, attempt_id, response.status,
                                              response.raw, response.headers, response.elapsed_s,
                                              response.connection_reused)
                        budget_result = store.settle_budget(attempt_id, response.status, response.raw)
                        if response.status == 429:
                            if store.attempt_count(task.cache_key) >= max_attempts:
                                store.fail(task.cache_key, owner, 'RATE_LIMIT_RETRY_CAP')
                                request_stop(); break
                            store.retry_rejected(task.cache_key, owner, attempt_id)
                            sleep(retry_delay(response.headers, store.attempt_count(task.cache_key)))
                            continue
                        if response.status >= 500:
                            store.fail(task.cache_key, owner, 'HTTP_5XX_NOT_RESENT', ambiguous=True)
                            request_stop(); break
                        accepted = parser(response.raw, response.status, task.payload, task.role)
                        store.finalize(task.cache_key, owner, attempt_id,
                                       legacy_result(accepted), accepted.get('response_id'))
                        if budget_result['halt'] or accepted.get('queue_stop') or accepted['outcome'] != 'COMPLETED_VALID':
                            request_stop()
                        break
                    else:
                        store.fail(task.cache_key, owner, 'RETRY_BUDGET_ALREADY_EXHAUSTED')
                        request_stop()
                except Exception as exc:
                    request_stop()
                    with error_lock:
                        errors.append(type(exc).__name__ + ':' + str(exc))
                    # Preserve SENT/receipts for no-POST reconciliation, never fabricate FINAL.
                    return
        except Exception as exc:
            request_stop()
            with error_lock:
                errors.append(type(exc).__name__ + ':' + str(exc))
        finally:
            transport.close()

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(worker) for _ in range(concurrency)]
        for future in futures:
            future.result()
    elapsed = time.monotonic() - started
    result = stage_summary(store, stage_id, concurrency, elapsed)
    result['previously_committed_successes'] = completed_before
    result['new_valid_successes'] = result['valid_successes'] - completed_before
    result['valid_successes_per_hour'] = result['new_valid_successes'] * 3600 / elapsed if elapsed else None
    result['errors'] = errors
    result['stopped'] = stop.is_set()
    result['budget'] = store.budget_summary()
    return result


def stage_summary(store, stage_id, concurrency, elapsed):
    rows = [r for r in store.rows() if r['stage_id'] == stage_id]
    valid = sum(r['state'] == 'FINAL' and json.loads(r['result'])['status'] == 'COMPLETED_VALID' for r in rows)
    with store.connect() as db:
        attempts = [dict(r) for r in db.execute('SELECT a.* FROM attempts a JOIN tasks t USING(cache_key) WHERE t.stage_id=?', (stage_id,))]
    latencies = sorted(a['elapsed_s'] for a in attempts if a['elapsed_s'] is not None)
    usage = {'input_tokens': 0, 'output_tokens': 0, 'total_tokens': 0}
    usage_present = 0
    connection_reuse = {'reused': 0, 'new_connection': 0, 'unknown': 0}
    for attempt in attempts:
        if not attempt['receipt_path']:
            continue
        try:
            receipt = json.loads(Path(attempt['receipt_path']).read_text('utf-8'))
            was_reused = receipt.get('connection_reused')
            connection_reuse['reused' if was_reused is True else 'new_connection' if was_reused is False else 'unknown'] += 1
            raw = json.loads((Path(attempt['receipt_path']).parent / 'response.bin').read_bytes())
            source = raw.get('usage') or {}
            if source:
                usage_present += 1
                for field in usage:
                    usage[field] += int(source.get(field, 0))
        except (ValueError, TypeError, OSError):
            pass
    import math
    post_attempts = sum(a['client_id'] is not None for a in attempts)
    invalid_keys = {r['cache_key'] for r in rows if r['state'] == 'FINAL' and json.loads(r['result'])['status'] != 'COMPLETED_VALID'}
    failures = sum(a['state'] in ('PRE_SEND_FAILURE', 'REJECTED_429', 'SENT') or
                   (a['http_status'] is not None and a['http_status'] >= 400) or
                   (a['state'] == 'FINAL' and a['cache_key'] in invalid_keys) for a in attempts)
    return {'stage_id': stage_id, 'concurrency': concurrency, 'selected_tasks': len(rows),
            'valid_successes': valid, 'elapsed_s': elapsed,
            'valid_successes_per_hour': valid * 3600 / elapsed if elapsed else None,
            'mean_response_latency_s': sum(latencies) / len(latencies) if latencies else None,
            'p95_response_latency_s': latencies[math.ceil(len(latencies) * .95) - 1] if latencies else None,
            'attempts': len(attempts), 'post_attempts': post_attempts,
            'retry_attempts': max(0, len(attempts) - len({a['cache_key'] for a in attempts})),
            'failed_attempts': failures, 'failure_rate': failures / len(attempts) if attempts else None,
            'usage': usage, 'responses_with_usage': usage_present,
            'http_connection_evidence': connection_reuse,
            'actual_cost': None, 'actual_cost_status': 'UNKNOWN_WITHOUT_ACTUAL_ACCOUNT_RATE',
            'states': store.counts(stage_id), 'finished_at_utc': utc()}


def original_cache_absent(path, keys):
    require(Path(path).is_file(), 'ORIGINAL_CACHE_MISSING')
    uri = Path(path).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db:
        for key in keys:
            require(db.execute('SELECT state FROM results WHERE cache_key=?', (key,)).fetchone() is None,
                    'SELECTED_TASK_ALREADY_PRESENT_IN_ORIGINAL_CACHE')


def prior_shards_check(shards, keys, response_id=None):
    require(type(shards) is list and shards, 'PRIOR_M4_SHARD_REQUIRED')
    for shard in shards:
        path = Path(shard['path']).resolve()
        require(file_sha(path) == shard['sha256'], 'PRIOR_SHARD_IDENTITY_CHANGED')
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
            rows = list(db.execute('SELECT cache_key,state,result,response_id FROM tasks'))
        require(len(rows) == shard['expected_valid_rows'] == 144, 'PRIOR_M4_COUNT_CHANGED')
        require(all(r[1] == 'FINAL' and json.loads(r[2])['status'] == 'COMPLETED_VALID' for r in rows), 'PRIOR_M4_NOT_VALID')
        require(not set(keys).intersection(r[0] for r in rows), 'SELECTED_TASK_ALREADY_IN_PRIOR_SHARD')
        if response_id:
            require(response_id not in {r[3] for r in rows}, 'PROVIDER_RESPONSE_ID_COLLIDES_WITH_PRIOR_SHARD')


class LiveGate:
    """Preserve both live processes and monitor serial M3 without changing it."""
    def __init__(self, selection, store):
        self.selection, self.store = selection, store
        self.lock = threading.Lock()
        self.last_sample = 0.0
        plan = json.loads(Path(selection['plan_path']).read_text('utf-8'))
        jobs = {entry['job_index'] for stage in selection['stages'] for entry in stage['tasks']}
        self.input_bindings = {}
        for index in jobs:
            job = plan['jobs'][index]
            require(job['method'] == 'FEW_SHOT' and job['split'] in ('valid', 'validation'), 'ONLY_DISJOINT_VALIDATION_TRIALS')
            self.input_bindings[job['input']['path']] = job['input']['sha256']
        monitor = selection['m3_monitor']
        require(monitor['baseline_success_per_hour'] > 0 and 0 < monitor['minimum_ratio'] < 1, 'M3_BASELINE_REQUIRED')
        require(monitor['sample_seconds'] >= 10 and monitor['window_seconds'] >= 60 and
                60 <= monitor['minimum_window_seconds'] <= monitor['window_seconds'], 'M3_MONITOR_WINDOW')

    def __call__(self):
        runtime_gate(self.selection['gate'])
        with self.lock:
            with self.store.connect() as db:
                require(db.execute("SELECT 1 FROM metadata WHERE name='m3_monitor_stop'").fetchone() is None, 'PERSISTENT_M3_MONITOR_STOP')
            now = time.time()
            config = self.selection['m3_monitor']
            if now - self.last_sample < config['sample_seconds']:
                return
            self.last_sample = now
            require(file_sha(self.selection['plan_path']) == self.selection['plan_sha256'], 'RUNTIME_PLAN_CHANGED')
            adapter = Path(self.selection['adapter_path'])
            require(file_sha(adapter) == self.selection['adapter_sha256'], 'RUNTIME_ADAPTER_CHANGED')
            for relative, expected in self.selection['adapter_tree_sha256'].items():
                require(file_sha(adapter.parent / relative) == expected, 'RUNTIME_FROZEN_HELPER_OR_PROMPT_CHANGED')
            for path, expected in self.input_bindings.items():
                require(file_sha(path) == expected, 'RUNTIME_VALIDATION_INPUT_CHANGED')
            for shard in self.selection['prior_shards']:
                require(file_sha(shard['path']) == shard['sha256'], 'RUNTIME_PRIOR_M4_SHARD_CHANGED')
            source = Path(self.selection['original_cache_path']).resolve()
            with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)) as old:
                count = old.execute("SELECT count(*) FROM results WHERE state='FINAL' AND json_extract(result,'$.status')='COMPLETED_VALID'").fetchone()[0]
            with self.store.connect() as db:
                db.execute('BEGIN IMMEDIATE')
                db.execute('INSERT INTO m3_samples VALUES(?,?)', (now, count))
                baseline = db.execute('SELECT sampled_at,valid_count FROM m3_samples WHERE sampled_at<=? ORDER BY sampled_at DESC LIMIT 1',
                                      (now - config['window_seconds'],)).fetchone()
                if baseline is None:
                    return
                elapsed = now - baseline[0]
                require(count >= baseline[1], 'M3_CACHE_COUNT_REGRESSED')
                rate = (count - baseline[1]) * 3600 / elapsed
                if elapsed >= config['minimum_window_seconds'] and rate < config['baseline_success_per_hour'] * config['minimum_ratio']:
                    evidence = {'measured_success_per_hour': rate, 'baseline_success_per_hour': config['baseline_success_per_hour'],
                                'minimum_ratio': config['minimum_ratio'], 'window_seconds': elapsed,
                                'first_count': baseline[1], 'last_count': count, 'observed_at_utc': utc()}
                    db.execute("INSERT OR IGNORE INTO metadata VALUES('m3_monitor_stop',?)", (canonical(evidence).decode(),))
                    db.commit()
                    raise RuntimeError('M3_SUBSTANTIAL_THROUGHPUT_DROP')


def export_merged_preview(store, original_cache_path, destination, batch_id):
    """Offline NEW database only. Never adopted or executed by this runner.

    The original source is opened mode=ro and backed up as one consistent SQLite
    snapshot. Its SENT rows are copied verbatim and never retried. A UNIQUE
    response_id constraint detects provider-ID collisions with old results.
    """
    destination = Path(destination).resolve()
    source = Path(original_cache_path).resolve()
    require(destination.is_relative_to(store.root) and destination != store.path and destination != source,
            'PREVIEW_MUST_BE_NEW_SIDECAR_FILE')
    require(not destination.exists(), 'PREVIEW_ALREADY_EXISTS')
    require(batch_id == store.binding['batch_id'], 'EXPORT_BATCH_CHANGED')
    tasks = store.rows()
    require(tasks and all(r['state'] == 'FINAL' and json.loads(r['result'])['status'] == 'COMPLETED_VALID'
                          for r in tasks), 'ALL_SELECTED_RESPONSES_MUST_BE_VALID')
    for row in tasks:
        task = Task(**json.loads(row['task_json'])); task.validate()
        require(task.cache_key == sha(canonical([batch_id, task.method, task.payload])), 'EXPORT_KEY_CHANGED')
    temporary = destination.with_name(destination.name + '.pending-' + uuid.uuid4().hex)
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = None
    try:
        old = sqlite3.connect(source.as_uri() + '?mode=ro', uri=True, timeout=30)
        copied = sqlite3.connect(temporary)
        try:
            old.backup(copied)
            copied.execute('PRAGMA synchronous=FULL')
            bound = copied.execute("SELECT value FROM metadata WHERE name='batch_id'").fetchone()
            require(bound and json.loads(bound[0]) == batch_id, 'LEGACY_BATCH_CHANGED')
            model = copied.execute("SELECT value FROM metadata WHERE name='model_identity'").fetchone()
            require(model is not None, 'LEGACY_MODEL_BINDING_MISSING')
            identity = json.loads(model[0])
            require(identity.get('endpoint') == store.binding['endpoint'] and identity.get('requested_model') == 'deepseek-flash', 'LEGACY_IDENTITY_CHANGED')
            before = list(copied.execute('SELECT cache_key,state,result,response_id FROM results ORDER BY cache_key'))
            before_keys = {r[0] for r in before}
            with copied:
                for row in tasks:
                    require(row['cache_key'] not in before_keys, 'PREVIEW_ALREADY_HAS_SELECTED_KEY')
                    copied.execute('INSERT INTO results(cache_key,state,result,response_id) VALUES(?,?,?,?)',
                                   (row['cache_key'], 'FINAL', row['result'], row['response_id']))
            after_old = list(copied.execute('SELECT cache_key,state,result,response_id FROM results ORDER BY cache_key'))
            after_old = [r for r in after_old if r[0] in before_keys]
            require(after_old == before, 'ORIGINAL_SNAPSHOT_CONTENT_CHANGED')
            sources = []
            for row in tasks:
                base = store.root / 'attempts' / row['active_attempt']
                receipt = json.loads((base / 'receipt.json').read_text('utf-8'))
                require(file_sha(base / 'response.bin') == receipt['response_sha256'], 'EXPORTED_RAW_CHANGED')
                sources.append({'cache_key': row['cache_key'], 'payload_sha256': sha(canonical(json.loads(row['task_json'])['payload'])),
                                'result_sha256': sha(row['result'].encode()),
                                'response_path': str(base / 'response.bin'), 'response_sha256': receipt['response_sha256'],
                                'receipt_path': str(base / 'receipt.json'), 'receipt_sha256': file_sha(base / 'receipt.json')})
            manifest = {'status': 'OFFLINE_MERGED_PREVIEW_ONLY_NOT_ADOPTED', 'created_at_utc': utc(),
                        'source_cache_path': str(source), 'old_snapshot_rows': len(before),
                        'old_snapshot_content_sha256': sha(canonical(before)),
                        'old_sent_preserved': sum(r[1] == 'SENT' for r in before),
                        'new_valid_rows': len(tasks), 'legacy_snapshot_unchanged': True,
                        'provider_response_id_uniqueness': 'PASS', 'binding': store.binding,
                        'new_row_sources': sources}
        finally:
            copied.close(); old.close()
        with temporary.open('r+b') as stream:
            os.fsync(stream.fileno())
        os.link(temporary, destination)
        if os.name == 'posix':
            fd = os.open(str(destination.parent), os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        manifest['preview_path'] = str(destination)
        manifest['preview_sha256'] = file_sha(destination)
        write_json(destination.with_suffix(destination.suffix + '.manifest.json'), manifest)
        return manifest
    finally:
        temporary.unlink(missing_ok=True)


def runtime_gate(spec):
    require(os.name == 'posix', 'LIVE_LINUX_ONLY')
    for role, stopped in (('controller', True), ('m3', False)):
        pid = spec[role + '_pid']
        script = spec[role + '_script_path']
        require(file_sha(script) == spec[role + '_script_sha256'], 'LIVE_SCRIPT_CHANGED')
        proc = Path('/proc') / str(pid)
        require(proc.exists(), 'LIVE_' + role.upper() + '_MISSING')
        command = proc.joinpath('cmdline').read_bytes().replace(b'\x00', b' ').decode()
        require(script in command, 'LIVE_PROCESS_IDENTITY_CHANGED')
        state = proc.joinpath('stat').read_text().split(') ', 1)[1].split()[0]
        require(state in ('T', 't') if stopped else state not in ('T', 't', 'Z', 'X'), 'LIVE_PROCESS_STATE_CHANGED')
        if role == 'm3':
            require('M3_train_validation' in command, 'ACTIVE_M3_PHASE_CHANGED')


def load_selection(path):
    selection = json.loads(Path(path).read_text('utf-8'))
    require(selection.get('version') == 2, 'SELECTION_VERSION')
    require(selection['endpoint'] == 'https://api.deepseek.com/responses', 'ENDPOINT_CHANGED')
    require(selection['requested_model'] == 'deepseek-flash', 'MODEL_CHANGED')
    budget_contract(selection['budget'])
    adapter_path = Path(selection['adapter_path'])
    require(file_sha(adapter_path) == selection['adapter_sha256'], 'FROZEN_ADAPTER_CHANGED')
    require(file_sha(selection['plan_path']) == selection['plan_sha256'], 'FROZEN_PLAN_CHANGED')
    adapter_files = selection.get('adapter_tree_sha256', selection.get('adapter_files'))
    require(type(adapter_files) is dict and 'frozen_sources.json' in adapter_files, 'FROZEN_SOURCE_MANIFEST_BINDING_REQUIRED')
    for required in ('prompts/cue_system.txt', 'prompts/zero_shot_system.txt', 'prompts/fewshot_system_v1.txt',
                     'prompts/cue_schema.json', 'prompts/zero_shot_schema.json'):
        require(required in adapter_files, 'PROMPT_BINDING_MISSING')
    for rel, expected in adapter_files.items():
        require(not Path(rel).is_absolute() and '..' not in Path(rel).parts, 'ADAPTER_PATH_ESCAPE')
        require(file_sha(adapter_path.parent / rel) == expected, 'FROZEN_HELPER_OR_PROMPT_CHANGED')
    spec = importlib.util.spec_from_file_location('unchanged_frozen_api_adapter', adapter_path)
    old_bytecode_setting = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        adapter = importlib.util.module_from_spec(spec); spec.loader.exec_module(adapter)
        flash, acceptance = adapter.frozen_helpers()
    finally:
        sys.dont_write_bytecode = old_bytecode_setting
    parser = lambda raw, status, payload, role: acceptance.classify_response(raw, status, payload, role, flash)
    plan = json.loads(Path(selection['plan_path']).read_text('utf-8'))
    require(plan['batch_id'] == selection['batch_id'], 'BATCH_CHANGED')
    require(Path(selection['original_cache_path']).resolve() == (Path(plan['output_root']) / 'final_response_cache.sqlite').resolve(), 'ORIGINAL_CACHE_PATH_CHANGED')
    root = Path(selection['sidecar_root']).resolve()
    require(root != Path(plan['output_root']).resolve() and root not in Path(selection['original_cache_path']).resolve().parents, 'SIDECAR_MUST_BE_INDEPENDENT')
    tasks, seen_keys, seen_payloads, loaded = [], set(), set(), {}
    require(1 <= len(selection['stages']) <= 3, 'SMALL_TRIAL_ONLY')
    require(sum(len(s['tasks']) for s in selection['stages']) <= 6000, 'TOTAL_TRIAL_CAP')
    require(len({s['stage_id'] for s in selection['stages']}) == len(selection['stages']), 'STAGE_ID_DUPLICATE')
    for stage in selection['stages']:
        require(stage['concurrency'] in (4, 8) and 1 <= len(stage['tasks']) <= 2000, 'CONTROLLED_STAGE_ONLY')
        positions = [(entry['job_index'], entry['row_index']) for entry in stage['tasks']]
        require(positions == sorted(positions), 'FROZEN_MANIFEST_ORDER_REQUIRED')
        for entry in stage['tasks']:
            ji, ri = entry['job_index'], entry['row_index']
            job = plan['jobs'][ji]
            # This is checked BEFORE reading any bound input, so test text is inaccessible.
            require(job['method'] == 'FEW_SHOT' and job['split'] in ('validation', 'valid'), 'ONLY_DISJOINT_VALIDATION_TRIALS')
            if ji not in loaded:
                loaded[ji] = adapter.bound_rows(job['input'])
            row = loaded[ji][ri]
            require(row['sample_id'] == entry['sample_id'], 'SELECTED_ROW_CHANGED')
            payload = adapter.render_payload(job['method'], row['text'], job.get('examples'))
            payload_sha = adapter.sha(adapter.canonical(payload))
            key = adapter.sha(adapter.canonical([plan['batch_id'], job['method'], payload]))
            require(payload_sha == entry['payload_sha256'] and key == entry['cache_key'], 'SELECTED_PAYLOAD_CHANGED')
            require(key not in seen_keys and payload_sha not in seen_payloads, 'DUPLICATE_SELECTED_REQUEST')
            seen_keys.add(key); seen_payloads.add(payload_sha)
            task = Task(key, payload, 'zero_shot', job['method'], job['dataset'], job['split'], ji, ri, row['sample_id'], stage['stage_id'])
            task.validate(); tasks.append(task)
    original_cache_absent(selection['original_cache_path'], seen_keys)
    prior_shards_check(selection['prior_shards'], seen_keys)
    return selection, tasks, parser


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--selection', required=True)
    parser.add_argument('--stage', required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--execute-small-stage', action='store_true')
    args = parser.parse_args()
    selection, tasks, classify = load_selection(args.selection)
    chosen = next((s for s in selection['stages'] if s['stage_id'] == args.stage), None)
    require(chosen is not None, 'STAGE_NOT_ALLOWLISTED')
    selected = [t for t in tasks if t.stage_id == args.stage]
    if args.dry_run:
        print(json.dumps({'status': 'DRY_RUN_PASS', 'api_requests': 0, 'selected': len(selected),
                          'selection_sha256': file_sha(args.selection), 'stage': args.stage}))
        return
    binding = {'selection_sha256': file_sha(args.selection), 'endpoint': selection['endpoint'],
               'requested_model': selection['requested_model'], 'batch_id': selection['batch_id'],
               'adapter_sha256': selection['adapter_sha256'], 'plan_sha256': selection['plan_sha256'],
               'budget': selection['budget'], 'prior_shards': selection['prior_shards'],
               'original_cache_path': selection['original_cache_path'], 'm3_monitor': selection['m3_monitor']}
    store = Store(selection['sidecar_root'], binding)
    try:
        store.add_tasks(tasks)
        store.recover(classify)
        completion_path = store.root / ('stage_' + args.stage + '_completion.json')
        if completion_path.exists():
            existing = json.loads(completion_path.read_text('utf-8'))
            require(not existing['stopped'] and existing['valid_successes'] == len(selected)
                    and store.counts(args.stage) == {'FINAL': len(selected)}, 'EXISTING_STAGE_REQUIRES_REVIEW')
            print(json.dumps({'status': 'REUSED_COMPLETED_STAGE', 'api_requests': 0,
                              'previous_measurement': existing}, ensure_ascii=False))
            return
        chosen_index = selection['stages'].index(chosen)
        for prior in selection['stages'][:chosen_index]:
            receipt_path = store.root / ('stage_' + prior['stage_id'] + '_completion.json')
            require(receipt_path.exists(), 'PRECEDING_STAGE_NOT_MEASURED')
            prior_result = json.loads(receipt_path.read_text('utf-8'))
            require(not prior_result['stopped'] and prior_result['valid_successes'] == len(prior['tasks']), 'PRECEDING_STAGE_NOT_PASSED')
        gate = LiveGate(selection, store)
        gate()
        original_cache_absent(selection['original_cache_path'], [t.cache_key for t in selected])
        result = run_stage(store, selected, chosen['concurrency'], classify,
                           lambda: ReusableHTTPS(os.environ.get('DEEPSEEK_API_KEY'), selection['endpoint']), gate)
        write_json(completion_path, result)
        print(json.dumps(result, ensure_ascii=False))
        if result['stopped'] or result['valid_successes'] != len(selected):
            raise SystemExit(2)
    finally:
        store.close()


if __name__ == '__main__':
    raise SystemExit('LIBRARY_ONLY_USE_PRODUCTION_API_WITH_FROZEN_PHASE_CONTRACT')
