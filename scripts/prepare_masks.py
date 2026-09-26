"""Build local observed-only training views with the unchanged A/B mask function."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdpl_frd.canonical_data import canonical_bytes, sha256, prepare_canonical_data

ROOT = Path(__file__).resolve().parents[1]

def prepare_views(data_root, output, dataset, seed, line, data_manifest, registry):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite prepared inputs')
    output.mkdir(parents=True, exist_ok=True)
    prepared = prepare_canonical_data(data_root, dataset, seed, line,
        output / 'mask.json', data_manifest, registry)
    known = sorted(prepared.mask['R']['indices'] + prepared.mask['K']['indices'])
    def view(dataset_view, indices):
        return {'sample_ids': [dataset_view.sample_ids[i] for i in indices],
                'texts': [dataset_view.texts[i] for i in indices],
                'group_keys': [list(dataset_view.group_keys[i]) for i in indices],
                'observed_labels': [dataset_view.observed_labels[i] for i in indices],
                'original_indices': list(indices)}
    views = {'known_train': view(prepared.train, known),
             'progressive_train': view(prepared.train, list(range(len(prepared.train)))),
             'validation': view(prepared.valid, list(range(len(prepared.valid))))}
    refs = {}
    for name, payload in views.items():
        raw = canonical_bytes(payload) + b'\n'
        with (output / (name + '.json')).open('xb') as f:
            f.write(raw)
        refs[name] = {'path': name + '.json', 'sha256': sha256(raw)}
    manifest = {'schema_version': 1, 'identity': {'dataset': dataset, 'seed': seed, 'line': line},
                'mask': prepared.mask, 'files': refs, 'source': prepared.provenance,
                'hidden_U_truth_exported': False, 'test_read': False}
    with (output / 'prepared.json').open('xb') as f:
        f.write(canonical_bytes(manifest) + b'\n')
    return manifest

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset', choices=['amazon_cg_or', 'bfrd_bengali'], required=True)
    p.add_argument('--seed', type=int, choices=[42, 2024, 2025], required=True)
    p.add_argument('--protocol', choices=['A', 'B'], required=True)
    p.add_argument('--data-manifest', type=Path, default=ROOT/'manifests/data_manifest.json')
    p.add_argument('--registry', type=Path, default=ROOT/'manifests/protocol_registry.json')
    a = p.parse_args()
    m = prepare_views(a.data, a.output, a.dataset, a.seed, a.protocol, a.data_manifest, a.registry)
    print(json.dumps({'identity': m['identity'], 'mask_sha256': m['mask']['mask_sha256'],
                      'hidden_U_truth_exported': False, 'test_read': False}))
if __name__ == '__main__':
    main()
