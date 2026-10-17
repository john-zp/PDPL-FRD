"""Path/manifest adaptation for the inherited M2/M3 scientific implementation."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

STAGE = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(STAGE / 'frozen_core'))
DATASETS = ('ott_op_spam_corpus', 'difraud_product_reviews')

def now(): return datetime.now(timezone.utc).isoformat()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_bytes())

def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode('utf-8')

def once(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        f.write(encoded(value)); f.flush(); os.fsync(f.fileno())

def safe(relative):
    p = (STAGE / relative).resolve()
    if Path(relative).is_absolute() or not p.is_relative_to(STAGE.resolve()):
        raise ValueError('Path outside new method scope')
    return p

def verify_entries(root, entries):
    root = Path(root).resolve()
    for e in entries:
        p = (root / e['path']).resolve()
        if Path(e['path']).is_absolute() or not p.is_relative_to(root) or sha(p) != e['sha256']:
            raise ValueError('Bound file changed: ' + e['path'])
        if 'bytes' in e and p.stat().st_size != e['bytes']: raise ValueError('Bound size changed')

def seal(folder):
    folder = Path(folder)
    items = [{'path': p.relative_to(folder).as_posix(), 'sha256': sha(p), 'bytes': p.stat().st_size}
             for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'SEAL.json']
    once(folder / 'SEAL.json', {'files': items, 'sealed_at_utc': now()})
    return sha(folder / 'SEAL.json')

def manifest(expected=None):
    path = STAGE / 'llm_training_grid_manifest.json'
    anchor = expected or (STAGE / 'MANIFEST_SHA256').read_text().strip()
    if sha(path) != anchor: raise ValueError('Training manifest changed')
    m = read(path)
    if (m['datasets'] != list(DATASETS) or m['methods'] != ['M2'] or m['seeds'] != [42, 2024, 2025]
        or m['replicates'] != ['replicate_1', 'replicate_2'] or m['protocol'] != 'A' or len(m['jobs']) != 12):
        raise ValueError('M2 extension scope changed')
    identities = {(j['dataset'], j['seed'], j['method'], j['replicate']) for j in m['jobs']}
    expected_jobs = {(d, s, 'M2', r) for d in DATASETS for s in (42, 2024, 2025) for r in ('replicate_1', 'replicate_2')}
    if identities != expected_jobs: raise ValueError('Missing/duplicate M2 job')
    verify_entries(STAGE, m['immutable_files'])
    for e in m['model_identity']['files']:
        p = Path(m['snapshot']) / e['name']
        if sha(p) != e['sha256'] or p.stat().st_size != e['bytes']: raise ValueError('Model identity changed')
    return m, anchor
