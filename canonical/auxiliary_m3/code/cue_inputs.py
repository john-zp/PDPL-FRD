"""Align frozen final M3 cues with observed text IDs; no API or hidden-label access."""
import hashlib
import json
from pathlib import Path
import numpy as np
import stage_io as io

DATASETS = ('ott_op_spam_corpus', 'difraud_product_reviews')

def load_cue_manifest(path, expected_keys):
    path = Path(path).resolve()
    manifest = io.read(path)
    if manifest['method'] != 'M3' or manifest['feature_keys'] != list(expected_keys):
        raise ValueError('Original six-cue definition/order changed')
    if manifest['request_model'] != 'deepseek-flash': raise ValueError('M3 request model changed')
    if set(manifest['datasets']) != set(DATASETS): raise ValueError('M3 cue dataset scope changed')
    for name in ('model_identity','prompt_version','prompt_sha256'):
        if not manifest.get(name): raise ValueError('Missing M3 cue identity: '+name)
    return manifest, io.sha(path)

def bound_file(root, relative, expected_sha):
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root): raise ValueError('Cue path outside frozen cue root')
    if io.sha(path) != expected_sha: raise ValueError('Final cue file changed: '+relative)
    return path

def aligned_cues(manifest_path, manifest, dataset, split, view):
    root = Path(manifest_path).resolve().parent
    entry = manifest['datasets'][dataset][split]
    path = bound_file(root, entry['path'], entry['sha256'])
    meta_path = bound_file(root, entry['metadata_path'], entry['metadata_sha256'])
    if meta_path.suffix == '.jsonl':
        metadata = [json.loads(line) for line in meta_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    else:
        metadata = io.read(meta_path)
        if isinstance(metadata, dict): metadata = metadata['rows']
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {'sample_ids','cues','cue_valid'}: raise ValueError('Unexpected final cue array schema')
        ids = f['sample_ids'].copy(); cues = f['cues'].copy(); valid = f['cue_valid'].copy()
    count = len(view['sample_ids'])
    if ids.dtype.kind != 'U' or len(ids) != count or len(set(ids.tolist())) != count:
        raise ValueError('Cue sample IDs missing or duplicated')
    if cues.shape != (count,6) or cues.dtype != np.float32 or valid.shape != (count,) or valid.dtype != np.float32:
        raise ValueError('M3 cue shape/dtype changed')
    if not np.isfinite(cues).all() or not ((cues >= 0) & (cues <= 1)).all() or not ((valid == 0) | (valid == 1)).all():
        raise ValueError('Invalid frozen M3 cues/validity')
    if not (cues[valid == 0] == .5).all(): raise ValueError('Invalid responses must retain the original neutral six-cue vector')
    by_id = {str(sid):i for i,sid in enumerate(ids.tolist())}
    meta = {str(row['sample_id']):row for row in metadata}
    if len(meta) != count or len(metadata) != count or set(meta) != set(by_id) or set(by_id) != set(view['sample_ids']):
        raise ValueError('Cue/text metadata sample IDs differ')
    order = []
    for sid,text in zip(view['sample_ids'],view['texts']):
        row = meta[sid]
        if row['text_sha256'] != hashlib.sha256(text.encode('utf-8')).hexdigest():
            raise ValueError('Cue text differs from frozen observed view: '+sid)
        if row['cue_valid'] not in (0,1) or row['cue_valid'] != float(valid[by_id[sid]]):
            raise ValueError('Cue validity differs from final metadata: '+sid)
        order.append(by_id[sid])
    return cues[order].copy(), valid[order].copy()
