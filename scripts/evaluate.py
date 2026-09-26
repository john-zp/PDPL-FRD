"""Explicit frozen evaluation; never fit a threshold on evaluation inputs.

checkpoint exports label-free predictions once. scores evaluates existing scores
using a validation-bound threshold. Both require user-provided local artifacts.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    prepare = sub.add_parser('prepare', help='offline label-free input tokenization, no model forward')
    prepare.add_argument('--view', type=Path, required=True)
    prepare.add_argument('--view-sha256', required=True)
    prepare.add_argument('--snapshot', type=Path, required=True)
    prepare.add_argument('--method', choices=['ce_known_label_balanced', 'ce_replay', 'paper_spec_pdpl', 'revised_pdpl_v1', 'M2', 'M3'], required=True)
    prepare.add_argument('--auxiliary', type=Path)
    prepare.add_argument('--auxiliary-sha256')
    prepare.add_argument('--output', type=Path, required=True)
    checkpoint = sub.add_parser('checkpoint', help='one-shot label-free checkpoint inference')
    checkpoint.add_argument('--binding', type=Path, required=True)
    checkpoint.add_argument('--snapshot', type=Path, required=True)
    checkpoint.add_argument('--output', type=Path, required=True)
    checkpoint.add_argument('--device', default='cuda:0')
    scores = sub.add_parser('scores', help='evaluate existing scores under already-frozen thresholds')
    scores.add_argument('--binding', type=Path, required=True)
    scores.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'prepare':
        from pdpl_frd.evaluation.prepare import prepare_inputs
        prepare_inputs(args.view, args.view_sha256, args.snapshot, args.output, args.method,
                       args.auxiliary, args.auxiliary_sha256)
    elif args.mode == 'checkpoint':
        from pdpl_frd.evaluation.export import export_checkpoint
        export_checkpoint(args.binding, args.snapshot, args.output, args.device)
    else:
        import numpy as np
        from pdpl_frd.evaluation.export import _bound, _once, sha_file
        from pdpl_frd.evaluation.metrics import evaluate_scores, shared_zero_shot_identity
        binding = json.loads(args.binding.read_bytes())
        root = args.binding.resolve().parent
        continuous = np.load(_bound(root, binding['scores']), allow_pickle=False)
        labels = np.load(_bound(root, binding['labels']), allow_pickle=False)
        result = evaluate_scores(labels, continuous, binding)
        if binding.get('method') == 'M4':
            result['identity'] = shared_zero_shot_identity(binding['dataset'], seed=binding.get('seed'))
        result['binding_sha256'] = sha_file(args.binding)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _once(args.output, result)


if __name__ == '__main__':
    main()
