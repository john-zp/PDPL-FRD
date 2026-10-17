"""Load only previously prepared observed views; never recover hidden labels."""
from pathlib import Path
import hashlib
import json


FIELDS = {'original_row_index', 'sample_id', 'text', 'observed_label'}


def payload(entry):
    path = Path(entry.get('deployed_path') or entry['local_path'])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry['sha256'] or len(raw) != entry['bytes']:
        raise ValueError('Bound observed input differs: ' + str(path))
    return raw


def rows(raw):
    parsed = [json.loads(line) for line in raw.splitlines()]
    if not parsed or any(set(row) not in (FIELDS, FIELDS | {'group'}, FIELDS | {'group_key'}) for row in parsed):
        raise ValueError('Unexpected observed-view fields; hidden labels are not accepted')
    ids = [row['original_row_index'] for row in parsed]
    if any(type(i) is not int or i < 0 for i in ids) or ids != sorted(set(ids)):
        raise ValueError('Observed rows must preserve unique original row order')
    if any(type(row['text']) is not str or type(row['observed_label']) is not int for row in parsed):
        raise ValueError('Invalid observed-view data types')
    if any(row['observed_label'] not in (-1, 0, 1) for row in parsed):
        raise ValueError('Invalid observed target')
    return parsed


def load_bound_views(binding):
    """Return known,U,validation ObservedDataset views and row-index records.

    U is a stable filter of an existing -1 view, not a new mask or relabeling.
    Its hidden truth is neither present nor inferred, including in Protocol A.
    """
    from pdpl_frd.canonical_data import ObservedDataset, canonical_bytes, sha256
    files = binding['files']
    observed = rows(payload(files['observed_train']))
    known = rows(payload(files['known_train']))
    validation = rows(payload(files['validation']))
    mask = json.loads(payload(files['mask']))
    identity = binding['identity']
    if (mask['dataset'], mask['line'], mask['seed']) != (identity['dataset'], identity['protocol'], identity['seed']):
        raise ValueError('Mask belongs to a different dataset/protocol/seed')
    selected = [row for row in observed if row['observed_label'] >= 0]
    if len(selected) != len(known):
        raise ValueError('Known-only view differs from observed view')
    # Different historical view exporters retained grouping differently; CE
    # ignores grouping. All scientific sampler/text/label identities must match.
    if any(any(a[k] != b[k] for k in FIELDS) for a, b in zip(selected, known)):
        raise ValueError('Known row order/text/observed labels differ')
    expected = {'R': 0, 'K': 1, 'U': -1}
    for key, target in expected.items():
        actual = [row['original_row_index'] for row in observed if row['observed_label'] == target]
        group_indices = mask[key]['indices'] if isinstance(mask[key], dict) else mask[key]
        if actual != sorted(group_indices):
            raise ValueError('Prepared observed labels differ from frozen ' + key + ' mask')
    if sha256(canonical_bytes([row['sample_id'] for row in observed])) != mask['sample_id_order_sha256']:
        raise ValueError('Observed sample order differs from frozen mask')
    if sha256(canonical_bytes([row['observed_label'] for row in observed])) != mask['observed_labels_sha256']:
        raise ValueError('Observed-label vector differs from frozen mask')
    if set(row['sample_id'] for row in observed) & set(row['sample_id'] for row in validation):
        raise ValueError('Train/validation sample identities overlap')
    if set(row['observed_label'] for row in known) != {0, 1}:
        raise ValueError('Known-only view needs both classes')
    if set(row['observed_label'] for row in validation) != {0, 1}:
        raise ValueError('Validation needs both classes')
    unlabeled = [row for row in observed if row['observed_label'] == -1]
    if not unlabeled:
        raise ValueError('PseudoLabel requires nonempty U')

    def view(items):
        return ObservedDataset(tuple(row['sample_id'] for row in items), tuple(row['text'] for row in items),
                               tuple(('unused_by_CE',) for row in items), tuple(row['observed_label'] for row in items))
    provenance = {'known_original_indices': [row['original_row_index'] for row in known],
                  'unlabeled_original_indices': [row['original_row_index'] for row in unlabeled],
                  'mask_sha256': mask['mask_sha256'], 'hidden_truth_read': False,
                  'source_files': files, 'U_filter': 'existing observed_label == -1, original order retained'}
    return view(known), view(unlabeled), view(validation), provenance
