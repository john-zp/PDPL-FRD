"""One approved Revised-PDPL v1 configuration; no hidden labels or test path."""
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .canonical_b_pdpl import PaperSpecEngine
from .canonical_a_data import BalancedKnownSampler
from .canonical_data import GroupAwarePairSampler
from .canonical_evaluation import operating_metrics, probabilities, validation_analysis
from .canonical_math import build_paper_projector
from .canonical_runtime import json_bytes, write_json, file_sha256, SHARED_PREFIXES
from .losses import supervised_ce_loss
from .reproducibility import state_sha256, rng_state_snapshot
from .revised_v1_math import select_capacity_gate


class RevisedEngine(PaperSpecEngine):
    """Inherit the frozen joint step verbatim; change only warm-up and mining."""
    def __init__(self, model, train, valid, data, config, output, replicate, context,
                 device, progressive_loader, audit):
        super().__init__(model, train, valid, data, config['common_config'],
                         config['paper_spec_math'], output, replicate, context, device)
        self.config = config
        self.warmup_sampler = BalancedKnownSampler(data.train, data.mask["seed"])
        self.progressive_loader, self.audit = progressive_loader, audit
        self.identity = {**config['identity'], 'replicate': replicate}
        if (self.identity['dataset'], self.identity['seed']) != (data.mask['dataset'], data.mask['seed']):
            raise ValueError('Runner job identity differs from sealed data mask')
        self.initial_private = self.model.initialization_hashes()['private_pdpl_sha256']
        self.selected_epoch, self.selected_phase = None, None
        self.best_score = -1.0

    def state_record(self):
        state = super().state_record()
        init = self.model.initialization_hashes()
        state.update(shared_path_sha256=init['shared_path_sha256'],
                     private_pdpl_sha256=init['private_pdpl_sha256'],
                     warmup_sampler_sha256=state_sha256(self.warmup_sampler.state_dict()),
                     pair_sampler_sha256=state_sha256(self.sampler.state_dict()))
        if self.global_step <= 200:
            state.update(private_gradients_none=all(p.grad is None for p in self.model.fake_learner.parameters()),
                         private_optimizer_state_entries=sum(bool(self.optimizer.state.get(p))
                                                             for p in self.model.fake_learner.parameters()))
        return state

    def checkpoint(self, state, phase):
        return {'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
                'RNG': rng_state_snapshot(), 'warmup_sampler': self.warmup_sampler.state_dict(),
                'pair_sampler': self.sampler.state_dict(), 'projector': self.projector,
                'Q': self.q.copy(), 'global_step': self.global_step,
                'evaluation_index': self.global_step // 200, 'phase': phase, 'state': state}

    def semantic_logits(self, batch):
        base = self.model.encoder(**{k: v for k, v in batch.items()
                                     if k in {'input_ids', 'attention_mask', 'token_type_ids'}})
        semantic = F.normalize(self.model.semantic_learner(base), p=2, dim=-1)
        return self.model.classifier(semantic).squeeze(-1)

    @torch.no_grad()
    def validation_logits(self):
        if self.projector is not None:
            return super().validation_logits()
        # Warm-up, including restoration of a selected warm-up checkpoint.
        self.model.eval()
        rows = []
        for start in range(0,len(self.data.valid),self.common['evaluation_batch_size']):
            indices = np.arange(start,min(start+self.common['evaluation_batch_size'],len(self.data.valid)))
            rows.append(self.semantic_logits(self.valid.batch(indices,self.device)).detach().cpu().numpy())
        result = np.concatenate(rows)
        if not np.isfinite(result).all():
            raise FloatingPointError('Non-finite warm-up validation logits')
        return result

    def warmup_step(self, step):
        self.model.train()
        idx = self.warmup_sampler.sample()
        targets = self.train.labels[torch.as_tensor(idx)].to(self.device)
        if targets.detach().cpu().tolist() != [0]*16 + [1]*16:
            raise ValueError('Warm-up must use observed 16R+16K only')
        batch = self.train.batch(idx, self.device)
        logits = self.semantic_logits(batch)
        loss = supervised_ce_loss(logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite warm-up CE')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        private_none = all(p.grad is None for p in self.model.fake_learner.parameters())
        if not private_none or self.projector is not None or len(self.q):
            raise ValueError('Warm-up private/Q/projector contract violated')
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.common['max_grad_norm'], error_if_nonfinite=True)
        self.optimizer.step()
        self.global_step += 1
        original = [self.data.original_indices[int(i)] for i in idx]
        sample = {'epoch': 1, 'epoch_step': step, 'optimizer_step': self.global_step,
                  'phase': 'warmup', 'round_index': None, 'input_order': 'R16_then_K16',
                  'input_sample_ids': [self.data.train.sample_ids[int(i)] for i in idx],
                  'original_row_indices': original, 'observed_targets': [0]*16+[1]*16,
                  'ce_mask': [True]*32, 'Q_sha256': state_sha256(self.q)}
        metrics = {'epoch': 1, 'epoch_step': step, 'optimizer_step': self.global_step,
                   'phase': 'warmup', 'round_index': None, 'loss': float(loss.detach().cpu()),
                   'ce': float(loss.detach().cpu()), 'gradient_norm_before_clip': float(norm.detach().cpu()),
                   'input_rows': 32, 'CE_unmasked_rows': 32, 'pseudo_rows': 0,
                   'private_gradients_none': private_none,
                   'private_optimizer_state_entries': sum(bool(self.optimizer.state.get(p)) for p in self.model.fake_learner.parameters()),
                   'projection_preference_RC_disentanglement': 'not_computed'}
        return sample, metrics

    @torch.no_grad()
    def projected_logits(self, indices):
        self.model.eval()
        rows = []
        for start in range(0, len(indices), 32):
            out = self.model(self.train.batch(indices[start:start+32], self.device),
                             self.projector, self.math['projection_delta'])
            rows.append(out['fake_logit'].detach().cpu().numpy())
        result = np.concatenate(rows)
        if not np.isfinite(result).all():
            raise FloatingPointError('Non-finite gate logits')
        return result

    def revised_mining(self, round_index):
        if self.global_step != 200*round_index:
            raise ValueError('Mining must follow global steps 200/400/600/800')
        source_state = self.state_record()
        previous = self.q.copy()
        reference = np.union1d(self.data.train.known_fake_indices(), previous)
        real = self.data.train.known_real_indices()
        unlabeled = self.data.train.unlabeled_indices()
        reference_features = self.fake_features(reference)
        self.projector, info = build_paper_projector(reference_features, self.math['projection_xi'])
        real_logits = self.projected_logits(real)
        unlabeled_logits = self.projected_logits(unlabeled)
        fake_u = self.fake_features(unlabeled)
        decision = select_capacity_gate(real_logits, unlabeled_logits, unlabeled,
                                        fake_u, reference_features, round_index)
        self.q = np.sort(decision['selected_ranked_indices'])
        numeric = {'R_logits': real_logits, 'U_logits': unlabeled_logits,
                   'R_probabilities': decision['R_probabilities'], 'U_probabilities': decision['U_probabilities'],
                   'cosine_scores': decision['cosine_scores'], 'reference_features': reference_features.numpy(),
                   'U_features': fake_u.numpy()}
        for name, value in numeric.items():
            np.save(self.output/f'round_{round_index}_{name}.npy', value, allow_pickle=False)
        torch.save(self.projector, self.output/f'round_{round_index}_projector.pt')
        eligible = decision['eligible_indices']
        record = {'round_index': round_index, 'source_optimizer_steps': self.global_step,
                  'rho': [0.12,0.18,0.24,0.30][round_index-1], 'source_state': source_state,
                  'previous_Q': previous.tolist(), 'reference_indices': reference.tolist(),
                  'reference_sample_ids': [self.data.train.sample_ids[i] for i in reference],
                  'R_indices': real.tolist(), 'R_sample_ids': [self.data.train.sample_ids[i] for i in real],
                  'U_indices': unlabeled.tolist(), 'U_sample_ids': [self.data.train.sample_ids[i] for i in unlabeled],
                  'quantile_rank': decision['quantile_rank'], 'tau': decision['tau'],
                  'R_below': decision['R_below'], 'R_equal': decision['R_equal'], 'R_above': decision['R_above'],
                  'R_acceptance_rate': decision['R_acceptance_rate'],
                  'alpha_gate': decision['alpha_gate'], 'quantile_rule': decision['quantile_rule'],
                  'original_epoch': decision['original_epoch'],
                  'capacity_fill_rate': decision['capacity_fill_rate'],
                  'E_indices': eligible.tolist(), 'E_sample_ids': [self.data.train.sample_ids[i] for i in eligible],
                  'eligible_count': len(eligible), 'capacity': decision['capacity'],
                  'selected_ranked_indices': decision['selected_ranked_indices'].tolist(),
                  'Q_indices': self.q.tolist(), 'selected_sample_ids': [self.data.train.sample_ids[i] for i in self.q],
                  'selected_count': len(self.q), 'numeric_sha256': {k: state_sha256(v) for k,v in numeric.items()},
                  'Q_sha256': state_sha256(self.q), 'projector_sha256': state_sha256(self.projector),
                  'projector_info': info, 'projection_source': 'K_union_previous_Q',
                  'gate_probability_path': 'current_previous_Q_projected_classification',
                  'hidden_truth_diagnostics': 'not_accessed'}
        write_json(self.output/f'round_{round_index}_gate.json', record)
        print(f'{self.replicate} round {round_index} at step {self.global_step}: tau={record["tau"]:.10g}, E={len(eligible)}, M={record["capacity"]}, Q={len(self.q)}', flush=True)

    def save_state(self, step):
        state = self.state_record()
        write_json(self.output/f'state_step_{step}.json', state)
        if step in (1,50,100):
            torch.save({'model': self.model.state_dict(), 'RNG': rng_state_snapshot(), 'state': state},
                       self.output/f'model_step_{step}.pt')
        if step == 200:
            if state['private_pdpl_sha256'] != self.initial_private:
                raise ValueError('Private fake branch changed during CE warm-up')
            checkpoint = self.checkpoint(state, 'warmup')
            torch.save(checkpoint, self.output/'warmup_step_200.pt')
            write_json(self.output/'warmup_step_200_checkpoint.json',
                       {'file_sha256': file_sha256(self.output/'warmup_step_200.pt'),
                        'content_sha256': state_sha256(checkpoint), 'state': state})
        return state

    def evaluate(self, state):
        step = self.global_step
        phase = 'warmup' if step == 200 else f'revised_round_{step//200-1}'
        logits = self.validation_logits()
        metrics = operating_metrics(self.valid.labels.numpy(), probabilities(logits), .5)
        np.save(self.output/f'validation_step_{step}_logits.npy', logits, allow_pickle=False)
        write_json(self.output/f'validation_step_{step}_metrics.json', metrics)
        if metrics['macro_f1'] > self.best_score:
            self.best_score = metrics['macro_f1']
            self.selected_epoch, self.selected_phase = step//200, phase
            checkpoint = self.checkpoint(state, phase)
            temporary = self.output/'best.pending.pt'
            torch.save(checkpoint, temporary)
            os.replace(temporary, self.output/'best.pt')
            write_json(self.output/f'best_saved_step_{step}.json',
                       {'file_sha256': file_sha256(self.output/'best.pt'),
                        'content_sha256': state_sha256(checkpoint), 'state': state})
        print(f'{self.replicate} validation at {step}: Macro-F1@.5={metrics["macro_f1"]:.9f}; best step={self.selected_epoch*200}', flush=True)

    def finish(self):
        write_json(self.output/'final_state.json', self.state_record())
        final_checkpoint = self.checkpoint(self.state_record(), 'revised_round_4')
        torch.save(final_checkpoint, self.output/'final_step_1000.pt')
        del final_checkpoint
        checkpoint = torch.load(self.output/'best.pt', map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model'])
        self.projector = None if checkpoint['projector'] is None else checkpoint['projector'].detach().cpu()
        for key, value in [('model_sha256', self.model.state_dict()), ('projector_sha256', self.projector),
                           ('optimizer_sha256', checkpoint['optimizer'])]:
            if state_sha256(value) != checkpoint['state'][key]:
                raise ValueError('Best checkpoint failed restoration: '+key)
        restored = self.validation_logits()
        expected = np.load(self.output/f'validation_step_{self.selected_epoch*200}_logits.npy', allow_pickle=False)
        if not np.array_equal(restored, expected):
            raise ValueError('Restored best logits differ')
        np.save(self.output/'best_validation_logits.npy', restored, allow_pickle=False)
        analysis = validation_analysis(self.valid.labels.numpy(), restored)
        write_json(self.output/'validation_analysis.json', analysis)
        checkpoint_hash = state_sha256(checkpoint)
        scores = probabilities(restored)
        with (self.output/'validation_predictions.csv').open('x', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['sample_id','split','label','logit','probability','prediction_fixed_0_5',
                             'prediction_validation_macro_f1','replicate','checkpoint_content_hash'])
            for sid,label,logit,p in zip(self.data.valid.sample_ids,self.valid.labels.tolist(),restored.tolist(),scores.tolist()):
                writer.writerow([sid,'validation',label,logit,p,int(p>=.5),int(p>=analysis['selected_threshold']),
                                 self.replicate,checkpoint_hash])
        write_json(self.output/'thresholds.json', {'identity': self.identity, 'analysis': analysis,
                   'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
                   'selected_global_step': self.selected_epoch*200, 'selected_phase': self.selected_phase,
                   'run_config_sha256': file_sha256(self.output/'run_config.json'),
                   'validation_predictions_sha256': file_sha256(self.output/'validation_predictions.csv'),
                   'validation_logits_sha256': file_sha256(self.output/'best_validation_logits.npy'),
                   'validation_labels_sha256': state_sha256(self.valid.labels),
                   'checkpoint_content_sha256': checkpoint_hash,
                   'checkpoint_file_sha256': file_sha256(self.output/'best.pt'), 'test_exported': False})
        write_json(self.output/'sampling_manifest.json', {'identity': self.identity, 'optimizer_steps': self.global_step,
                   'sampling_trajectory_sha256': file_sha256(self.output/'sampling_trajectory.jsonl'),
                   'warmup_sampling_trajectory_sha256': file_sha256(self.output/'warmup_sampling_trajectory.jsonl'),
                   'joint_sampling_trajectory_sha256': file_sha256(self.output/'joint_sampling_trajectory.jsonl'),
                   'mask_sha256': self.data.mask['mask_sha256'], 'source_hashes': self.context['source_hashes'],
                   'run_config_sha256': file_sha256(self.output/'run_config.json'), 'sealed': True})
        artifacts = {p.name: file_sha256(p) for p in sorted(self.output.iterdir()) if p.is_file()}
        write_json(self.output/'completion.json', {'status': 'COMPLETE_REPLICATE_GATE_PENDING',
                   'identity': self.identity, 'optimizer_steps': self.global_step,
                   'selected_epoch': self.selected_epoch, 'selected_evaluation_index': self.selected_epoch,
                   'selected_global_step': self.selected_epoch*200, 'selected_phase': self.selected_phase,
                   'best_model_sha256': checkpoint['state']['model_sha256'],
                   'best_projector_sha256': checkpoint['state']['projector_sha256'],
                   'checkpoint_content_sha256': checkpoint_hash, 'artifacts': artifacts,
                   'test_exported': False, 'hidden_U_audit_performed': False})

    def fit(self):
        self.output.mkdir(parents=True, exist_ok=False)
        write_json(self.output/'run_config.json', {'identity': self.identity, 'common': self.common,
                   'paper_spec_math': self.math, 'revised_v1': self.config['revised_v1'], 'context': self.context})
        init = self.model.initialization_hashes()
        write_json(self.output/'initialization.json', {**init, 'state_before_training': self.state_record(),
                   'optimizer_defaults': self.optimizer.defaults, 'supervised_warmup_steps': 200,
                   'subtree_sha256': {p: state_sha256({k:v for k,v in self.model.state_dict().items() if k.startswith(p)})
                                     for p in (*SHARED_PREFIXES, 'fake_learner.')}})
        try:
            with (self.output/'sampling_trajectory.jsonl').open('xb') as all_samples, \
                 (self.output/'training_trajectory.jsonl').open('xb') as all_losses:
                for evaluation_index in range(1,6):
                    warmup = evaluation_index == 1
                    if not warmup:
                        self.revised_mining(evaluation_index-1)
                    phase = 'warmup' if warmup else 'joint'
                    mode = 'xb' if warmup or evaluation_index == 2 else 'ab'
                    with (self.output/f'{phase}_sampling_trajectory.jsonl').open(mode) as samples, \
                         (self.output/f'{phase}_training_trajectory.jsonl').open(mode) as losses:
                        for step in range(1,201):
                            if warmup:
                                sample, metrics = self.warmup_step(step)
                            else:
                                sample, metrics = PaperSpecEngine.train_step(self,evaluation_index,step)
                                for value in (sample,metrics):
                                    value.update(phase='joint', round_index=evaluation_index-1)
                            for stream,value in ((samples,sample),(all_samples,sample),(losses,metrics),(all_losses,metrics)):
                                stream.write(json_bytes(value))
                            if warmup and step in (1,50,100):
                                self.save_state(step)
                            if step % 20 == 0:
                                for stream in (samples,losses,all_samples,all_losses): stream.flush()
                                print(f'{self.replicate} {phase} step {self.global_step}/1000 loss={metrics["loss"]:.7f}',flush=True)
                        for stream in (samples,losses,all_samples,all_losses):
                            stream.flush(); os.fsync(stream.fileno())
                    state = self.save_state(self.global_step)
                    self.evaluate(state)
                    if warmup:
                        # The callback seals the boundary before opening/tokenizing any U.
                        next_data, next_tokens, receipt = self.progressive_loader(self, state)
                        before = (state_sha256(self.model.state_dict()), state_sha256(self.optimizer.state_dict()),
                                  state_sha256(rng_state_snapshot()))
                        self.data, self.train = next_data, next_tokens
                        self.sampler.train = next_data.train
                        if before != (state['model_sha256'],state['optimizer_sha256'],state['rng_sha256']):
                            raise ValueError('Data transition changed model/optimizer/RNG')
            if self.global_step != 1000:
                raise ValueError('Incomplete budget')
            self.finish()
        except Exception as exc:
            write_json(self.output/'failure.json', {'type':type(exc).__name__, 'message':str(exc),
                       'optimizer_steps_completed':self.global_step, 'action':'STOP_NO_OTHER_CONFIGS'})
            raise
