"""USB PseudoLabel loss with the approved matched-RoBERTa adapter.

No test reader, training launcher, model downloader, or hidden-label reader.
The caller authenticates inputs, initialization, dependencies and output scope.
Existing PDPL modules are imported read-only and are never patched.
"""
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from pdpl_frd.canonical_a_data import BalancedKnownSampler
from pdpl_frd.canonical_evaluation import probabilities, operating_metrics, validation_analysis
from pdpl_frd.canonical_runtime import file_sha256, json_bytes, write_json
from pdpl_frd.reproducibility import state_sha256, rng_state_snapshot


METHOD = 'usb_pseudolabel_matched_roberta'
DATASETS = ('amazon_cg_or', 'bfrd_bengali', 'ott_op_spam_corpus', 'difraud_product_reviews')


def pseudolabel_loss(observed_logits, observed_targets, unlabeled_logits, update_index):
    """Frozen proposal: confidence >= .95; denominator 16; zero-indexed ramp."""
    if observed_logits.shape != (32,) or observed_targets.shape != (32,) or unlabeled_logits.shape != (16,):
        raise ValueError('Expected exactly 32 observed rows and 16 unlabeled rows')
    if not 0 <= update_index < 1000:
        raise ValueError('Update index outside the approved 1,000-step budget')
    if not bool(((observed_targets == 0) | (observed_targets == 1)).all()):
        raise ValueError('Observed CE must contain only genuine/fake observed labels')
    with torch.no_grad():
        probability = unlabeled_logits.sigmoid()
        pseudo_targets = (probability >= .5).to(unlabeled_logits.dtype)
        accepted = torch.maximum(probability, 1 - probability) >= .95
    supervised = F.binary_cross_entropy_with_logits(observed_logits, observed_targets.to(observed_logits.dtype))
    unsupervised = (F.binary_cross_entropy_with_logits(unlabeled_logits, pseudo_targets, reduction='none')
                    * accepted.to(unlabeled_logits.dtype)).mean()
    ramp = min(update_index / 400., 1.)
    total = supervised + ramp * unsupervised
    return total, supervised, unsupervised, accepted, pseudo_targets, ramp


class PseudoLabelEngine:
    """Observed and U views are separate; observed order matches frozen CE."""
    def __init__(self, model, known_tokens, unlabeled_tokens, validation_tokens,
                 known_view, unlabeled_view, validation_view, common, context,
                 replicate, output, device, audit):
        if context['dataset'] not in DATASETS or context['line'] not in ('A', 'B'):
            raise ValueError('Outside the authorized four-dataset A/B scope')
        if context['seed'] not in (42, 2024, 2025) or replicate not in ('replicate_1', 'replicate_2'):
            raise ValueError('Outside approved seed/repeat scope')
        expected = {'learning_rate': 2e-5, 'weight_decay': .01, 'max_grad_norm': 1,
                    'epochs': 5, 'optimizer_steps_per_epoch': 200, 'total_optimizer_steps': 1000}
        if any(common[k] != v for k, v in expected.items()):
            raise ValueError('Training budget/optimizer differs from approved proposal')
        if set(known_view.observed_labels) != {0, 1} or not len(unlabeled_view):
            raise ValueError('Both observed classes and nonempty U required')
        if set(unlabeled_view.observed_labels) != {-1}:
            raise ValueError('U view must conceal all ground-truth labels')
        if set(known_view.sample_ids) & set(unlabeled_view.sample_ids):
            raise ValueError('Known and unlabeled views must be disjoint')
        if any(int(v) != -1 for v in unlabeled_tokens.labels.tolist()):
            raise ValueError('Tokenized U must preserve the hidden-label mask')
        self.model = model.to(device)
        self.known, self.unlabeled, self.valid = known_tokens, unlabeled_tokens, validation_tokens
        self.known_view, self.unlabeled_view, self.valid_view = known_view, unlabeled_view, validation_view
        self.common, self.context = common, context
        self.replicate, self.output, self.device, self.audit = replicate, Path(output), torch.device(device), audit
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01)
        self.sampler = BalancedKnownSampler(known_view, context['seed'])
        self.u_rng = np.random.RandomState(context['seed'] + 100000)
        self.global_step = 0

    def sampler_state(self):
        name, values, pos, has_gauss, cached = self.u_rng.get_state()
        return {'observed': self.sampler.state_dict(), 'unlabeled_seed': self.context['seed'] + 100000,
                'unlabeled_rng_state': [name, values.tolist(), pos, has_gauss, cached]}

    def state(self):
        return {'model_sha256': state_sha256(self.model.state_dict()),
                'optimizer_sha256': state_sha256(self.optimizer.state_dict()),
                'rng_sha256': state_sha256(rng_state_snapshot()),
                'sampler_sha256': state_sha256(self.sampler_state()), 'optimizer_steps': self.global_step}

    @torch.no_grad()
    def validation_logits(self):
        self.model.eval()
        output = []
        for start in range(0, len(self.valid_view), self.common['evaluation_batch_size']):
            indices = np.arange(start, min(start + self.common['evaluation_batch_size'], len(self.valid_view)))
            output.append(self.model(self.valid.batch(indices, self.device)).detach().cpu().numpy())
        logits = np.concatenate(output)
        if not np.isfinite(logits).all():
            raise FloatingPointError('Nonfinite validation output')
        return logits

    def train_step(self, epoch, step):
        self.model.train()
        known_indices = self.sampler.sample()
        u_indices = self.u_rng.choice(len(self.unlabeled_view), 16, replace=True).astype(np.int64)
        targets = self.known.labels[torch.as_tensor(known_indices)].to(self.device)
        if targets.tolist() != [0] * 16 + [1] * 16:
            raise ValueError('Frozen observed sampler order differs from R16 then K16')
        # Two ordered forwards match the USB labeled-then-unlabeled path.
        # There are no batch-normalization modules in this RoBERTa adapter.
        observed_logits = self.model(self.known.batch(known_indices, self.device))
        unlabeled_logits = self.model(self.unlabeled.batch(u_indices, self.device))
        total, supervised, unsupervised, accepted, pseudo, ramp = pseudolabel_loss(
            observed_logits, targets, unlabeled_logits, self.global_step)
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite PseudoLabel loss; no cutoff/budget fallback')
        self.optimizer.zero_grad(set_to_none=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.global_step += 1
        sample = {'epoch': epoch, 'epoch_step': step, 'optimizer_step': self.global_step,
                  'observed_ids': [self.known_view.sample_ids[i] for i in known_indices],
                  'observed_targets': targets.tolist(),
                  'unlabeled_ids': [self.unlabeled_view.sample_ids[i] for i in u_indices],
                  'unlabeled_observed_targets': [-1] * 16,
                  'pseudo_targets': pseudo.long().tolist(), 'accepted_mask': accepted.tolist(),
                  'input_order': 'observed_R16_K16_forward_then_U16_forward', 'ramp': ramp}
        metrics = {'epoch': epoch, 'epoch_step': step, 'optimizer_step': self.global_step,
                   'loss': float(total.detach()), 'supervised': float(supervised.detach()),
                   'unsupervised': float(unsupervised.detach()), 'ramp': ramp,
                   'accepted_count': int(accepted.sum()), 'unsupervised_denominator': 16,
                   'gradient_norm_before_clip': float(norm), 'input_rows': 48}
        return sample, metrics

    def fit(self):
        self.output.mkdir(parents=True, exist_ok=False)
        identity = {'method': METHOD, 'dataset': self.context['dataset'], 'line': self.context['line'],
                    'seed': self.context['seed'], 'replicate': self.replicate}
        write_json(self.output / 'run_config.json', {'identity': identity, 'common': self.common,
                   'context': self.context, 'recipe': {'cutoff': .95, 'ramp_denominator_updates': 400,
                   'ramp_zero_indexed': True, 'observed_rows': 32, 'unlabeled_rows': 16,
                   'ema': False, 'scheduler': False, 'amp': False, 'augmentation': False}})
        init = self.model.initialization_hashes()
        if init['shared_path_sha256'] != self.context['shared_initialization_sha256']:
            raise ValueError('Initialization differs from paired frozen RoBERTa shared path')
        write_json(self.output / 'initialization.json', {**init, 'state_before_training': self.state(),
                   'optimizer_defaults': self.optimizer.defaults})
        best = -1.
        selected = None
        try:
            with (self.output / 'sampling_trajectory.jsonl').open('xb') as samples, \
                 (self.output / 'training_trajectory.jsonl').open('xb') as trajectory:
                for epoch in range(1, 6):
                    started = time.monotonic()
                    for step in range(1, 201):
                        sample, metrics = self.train_step(epoch, step)
                        samples.write(json_bytes(sample)); trajectory.write(json_bytes(metrics))
                        if step % 20 == 0:
                            samples.flush(); trajectory.flush()
                            print(f'{METHOD} {self.replicate} {self.global_step}/1000', flush=True)
                    samples.flush(); trajectory.flush(); os.fsync(samples.fileno()); os.fsync(trajectory.fileno())
                    state = self.state()
                    logits = self.validation_logits()
                    metric = operating_metrics(self.valid.labels.numpy(), probabilities(logits), .5)
                    np.save(self.output / f'epoch_{epoch}_validation_logits.npy', logits, allow_pickle=False)
                    write_json(self.output / f'epoch_{epoch}_state.json', state)
                    write_json(self.output / f'epoch_{epoch}_validation.json', metric)
                    if metric['macro_f1'] > best:
                        best, selected = metric['macro_f1'], epoch
                        checkpoint = {'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
                                      'sampler': self.sampler_state(), 'RNG': rng_state_snapshot(),
                                      'epoch': epoch, 'state': state, 'identity': identity}
                        pending = self.output / 'best.pending.pt'
                        torch.save(checkpoint, pending); os.replace(pending, self.output / 'best.pt')
                        write_json(self.output / f'epoch_{epoch}_best_saved.json',
                                   {'sha256': file_sha256(self.output / 'best.pt'), 'state': state})
                    print(f'{METHOD} {self.replicate} epoch {epoch} complete; seconds={time.monotonic()-started:.1f}', flush=True)
            if self.global_step != 1000:
                raise ValueError('Incomplete approved budget')
            write_json(self.output / 'final_state.json', self.state())
            checkpoint = torch.load(self.output / 'best.pt', map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model'])
            if state_sha256(self.model.state_dict()) != checkpoint['state']['model_sha256']:
                raise ValueError('Selected checkpoint content mismatch')
            if state_sha256(checkpoint['optimizer']) != checkpoint['state']['optimizer_sha256']:
                raise ValueError('Selected checkpoint optimizer mismatch')
            restored = self.validation_logits()
            if not np.array_equal(restored, np.load(self.output / f'epoch_{selected}_validation_logits.npy', allow_pickle=False)):
                raise ValueError('Selected checkpoint validation reproduction mismatch')
            np.save(self.output / 'best_validation_logits.npy', restored, allow_pickle=False)
            analysis = validation_analysis(self.valid.labels.numpy(), restored)
            write_json(self.output / 'validation_analysis.json', analysis)
            with (self.output / 'validation_predictions.csv').open('x', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['sample_id', 'split', 'label', 'logit', 'probability', 'prediction_fixed_0_5',
                                 'prediction_validation_macro_f1', 'replicate', 'checkpoint_content_hash'])
                for sid, label, logit, score in zip(self.valid_view.sample_ids, self.valid.labels.tolist(), restored.tolist(), probabilities(restored).tolist()):
                    writer.writerow([sid, 'validation', label, logit, score, int(score >= .5),
                                     int(score >= analysis['selected_threshold']), self.replicate, checkpoint['state']['model_sha256']])
            write_json(self.output / 'thresholds.json', {'identity': identity, 'analysis': analysis,
                       'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
                       'run_config_sha256': file_sha256(self.output / 'run_config.json'),
                       'validation_predictions_sha256': file_sha256(self.output / 'validation_predictions.csv'),
                       'validation_logits_sha256': file_sha256(self.output / 'best_validation_logits.npy'),
                       'validation_labels_sha256': state_sha256(self.valid.labels),
                       'checkpoint_content_sha256': checkpoint['state']['model_sha256'],
                       'checkpoint_file_sha256': file_sha256(self.output / 'best.pt'), 'test_exported': False})
            write_json(self.output / 'sampling_manifest.json', {'identity': identity, 'sealed': True,
                       'optimizer_steps': self.global_step, 'sampling_trajectory_sha256': file_sha256(self.output / 'sampling_trajectory.jsonl'),
                       'mask_sha256': self.context['mask_sha256'], 'hidden_U_truth_accessed': False})
            audit = self.audit.record()
            if audit.get('denied_accesses'):
                raise PermissionError('Input audit contains denied accesses')
            write_json(self.output / 'file_access_audit.json', audit)
            artifacts = {p.name: file_sha256(p) for p in sorted(self.output.iterdir()) if p.is_file()}
            write_json(self.output / 'completion.json', {'status': 'COMPLETE_BASELINE_REPLICATE_GATE_PENDING',
                       'identity': identity, 'optimizer_steps': 1000, 'selected_epoch': selected,
                       'best_model_sha256': checkpoint['state']['model_sha256'], 'artifacts': artifacts,
                       'test_exported': False, 'anomalies': []})
        except Exception as exc:
            write_json(self.output / 'failure.json', {'type': type(exc).__name__, 'message': str(exc),
                       'optimizer_steps_completed': self.global_step, 'action': 'STOP_AFFECTED_BASELINE'})
            raise
