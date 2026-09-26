"""Sealed auxiliary learning functions, repackaged with portable artifact I/O.
The core and side head are jointly trained by observed-label CE. Cues do not
enter cosine mining, projector construction, preference credibility or RC directly.
"""
import csv
import os
import numpy as np
import torch
from . import io
from .heads import AuxiliaryLogitHead
from pdpl_frd.canonical_a_a3 import PaperSpecEngine
from pdpl_frd.canonical_runtime import make_transformer_model
from pdpl_frd.canonical_evaluation import operating_metrics, probabilities, validation_analysis
from pdpl_frd.canonical_math import paper_calibration
from pdpl_frd.losses import supervised_ce_loss, preference_dpo_loss, disentanglement_loss
from pdpl_frd.reproducibility import state_sha256, rng_state_snapshot

def build_model(snapshot, common, seed, method):
    model = make_transformer_model(snapshot, common, seed)
    core_initialization = model.initialization_hashes()
    rng_before = state_sha256(rng_state_snapshot())
    model.side_head = AuxiliaryLogitHead(method, seed)
    if state_sha256(rng_state_snapshot()) != rng_before:
        raise ValueError('Side-head construction changed training RNG')
    meta = {'core': core_initialization, 'side_head_sha256': state_sha256(model.side_head.state_dict()),
            'full_model_sha256': state_sha256(model.state_dict()), 'method': method,
            'side_head_parameter_count': sum(p.numel() for p in model.side_head.parameters()),
            'rng_restored': True, 'side_head_seed': seed, 'side_head_protocol': model.side_head.initialization_protocol}
    if meta['side_head_parameter_count'] != {'M2': 161, 'M3': 129}[method]:
        raise ValueError('Side-head topology changed')
    if model.signal_projection is not None or model.use_llm_features:
        raise ValueError('Legacy fusion forbidden')
    return model, meta

class AuxiliaryEngine(PaperSpecEngine):
    def __init__(self, *args, features, cue_valid, initial, **kwargs):
        super().__init__(*args, **kwargs)
        self.features = {k: torch.from_numpy(v.copy()) for k, v in features.items()}
        self.cue_valid = {k: torch.from_numpy(v.copy()) for k, v in cue_valid.items()}
        self.initial = initial
        all_parameters = {id(p) for g in self.optimizer.param_groups for p in g['params']}
        if not {id(p) for p in self.model.side_head.parameters()} <= all_parameters:
            raise ValueError('Side head missing from optimizer')

    def augmented(self, core_logit, indices, split):
        index = torch.as_tensor(np.asarray(indices), dtype=torch.long)
        return self.model.side_head.augment(core_logit, self.features[split][index].to(self.device),
                                           self.cue_valid[split][index].to(self.device))

    @torch.no_grad()
    def validation_logits(self):
        self.model.eval(); rows = []
        for start in range(0, len(self.data.valid), self.common['evaluation_batch_size']):
            idx = np.arange(start, min(start + self.common['evaluation_batch_size'], len(self.data.valid)))
            core = self.model(self.valid.batch(idx, self.device), self.projector, self.math['projection_delta'])
            rows.append(self.augmented(core['fake_logit'], idx, 'validation').cpu().numpy())
        logits = np.concatenate(rows)
        if not np.isfinite(logits).all(): raise FloatingPointError('Non-finite validation logits')
        return logits

    def train_step(self, epoch, step):
        self.model.train()
        winners, losers = self.sampler.sample(self.q, n_pairs=self.common['pairs_per_step'])
        indices = np.r_[winners, losers]
        targets = self.train.labels[torch.as_tensor(indices)].to(self.device)
        # Original independent forward order; no auxiliary input enters either preference call.
        out_w = self.model(self.train.batch(winners, self.device), self.projector, self.math['projection_delta'])
        out_l = self.model(self.train.batch(losers, self.device), self.projector, self.math['projection_delta'])
        out_m = self.model(self.train.batch(indices, self.device), self.projector, self.math['projection_delta'])
        w, l, rc = paper_calibration(out_w['credibility_score'], out_l['credibility_score'],
                                     self.math['preference_beta'], self.model.classifier.parameters())
        pref = preference_dpo_loss(w, l, beta=self.math['preference_beta'])
        ce = supervised_ce_loss(self.augmented(out_m['fake_logit'], indices, 'train'), targets)
        dis = .5 * (disentanglement_loss(out_w['semantic_h'], out_w['fake_h'])
                    + disentanglement_loss(out_l['semantic_h'], out_l['fake_h']))
        loss = self.math['lambda_ce'] * ce + self.math['lambda_pref'] * pref + self.math['lambda_dis'] * dis
        if not torch.isfinite(loss): raise FloatingPointError('Non-finite frozen joint objective')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.common['max_grad_norm'], error_if_nonfinite=True)
        self.optimizer.step(); self.global_step += 1
        t = targets.detach().cpu().tolist()
        sample = {'epoch': epoch, 'epoch_step': step, 'optimizer_step': self.global_step,
                  'winner_indices': winners.tolist(), 'loser_indices': losers.tolist(),
                  'input_sample_ids': [self.data.train.sample_ids[i] for i in indices],
                  'observed_targets': t, 'ce_mask': [v >= 0 for v in t],
                  'input_order': 'winners_then_losers', 'Q_sha256': state_sha256(self.q)}
        metrics = {'epoch': epoch, 'epoch_step': step, 'optimizer_step': self.global_step,
                   'loss': float(loss.detach().cpu()), 'ce': float(ce.detach().cpu()),
                   'preference': float(pref.detach().cpu()), 'disentanglement': float(dis.detach().cpu()),
                   'gradient_norm_before_clip': float(norm.detach().cpu()), 'RC': rc,
                   'input_rows': len(indices), 'CE_unmasked_rows': sum(v >= 0 for v in t),
                   'pseudo_rows': sum(v == -1 for v in t)}
        return sample, metrics

    def fit(self):
        self.output.mkdir(parents=True, exist_ok=False)
        io.once(self.output / 'run_config.json', {'common': self.common, 'paper_spec_math': self.math,
                 'context': self.context, 'replicate': self.replicate})
        io.once(self.output / 'initialization.json', {**self.initial, 'state_before_mining': self.state_record(),
                 'optimizer_defaults': self.optimizer.defaults, 'supervised_warmup': 'not_applicable'})
        best_score = -1.0; selected = None
        with (self.output / 'sampling_trajectory.jsonl').open('xb') as samples, (self.output / 'training_trajectory.jsonl').open('xb') as trace:
            for epoch in range(1, 6):
                self.epoch_mining(epoch)
                for step in range(1, 201):
                    sampling, metrics = self.train_step(epoch, step)
                    samples.write(io.encoded(sampling)); trace.write(io.encoded(metrics))
                    if step % 20 == 0:
                        samples.flush(); trace.flush()
                        print(f"ENGINEERING optimizer_updates={self.global_step}/1000", flush=True)
                for f in (samples, trace): f.flush(); os.fsync(f.fileno())
                state = self.state_record()
                logits = self.validation_logits()
                metric = operating_metrics(self.valid.labels.numpy(), probabilities(logits), .5)
                np.save(self.output / f'epoch_{epoch}_validation_logits.npy', logits, allow_pickle=False)
                io.once(self.output / f'epoch_{epoch}_state.json', state)
                io.once(self.output / f'epoch_{epoch}_validation.json', metric)
                if metric['macro_f1'] > best_score:
                    best_score = metric['macro_f1']; selected = epoch
                    checkpoint = {'model': self.model.state_dict(), 'projector': self.projector,
                                  'optimizer': self.optimizer.state_dict(), 'sampler': self.sampler.state_dict(),
                                  'RNG': rng_state_snapshot(), 'epoch': epoch, 'state': state}
                    tmp = self.output / 'best.pending.pt'
                    torch.save(checkpoint, tmp); os.replace(tmp, self.output / 'best.pt')
                    io.once(self.output / f'epoch_{epoch}_best_saved.json', {'sha256': io.sha(self.output / 'best.pt'), 'state': state})
                print(f'ENGINEERING epoch={epoch}/5 validation_checkpoint_cycle_complete=true', flush=True)
        if self.global_step != 1000: raise ValueError('Training budget mismatch')
        io.once(self.output / 'final_state.json', self.state_record())
        checkpoint = torch.load(self.output / 'best.pt', map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model']); self.projector = checkpoint['projector'].cpu()
        for key, field in [('model', 'model_sha256'), ('projector', 'projector_sha256'), ('optimizer', 'optimizer_sha256'),
                           ('sampler', 'sampler_sha256'), ('RNG', 'rng_sha256')]:
            if state_sha256(checkpoint[key]) != checkpoint['state'][field]: raise ValueError('Checkpoint content mismatch')
        restored = self.validation_logits()
        if not np.array_equal(restored, np.load(self.output / f'epoch_{selected}_validation_logits.npy', allow_pickle=False)):
            raise ValueError('Restored best logits mismatch')
        np.save(self.output / 'best_validation_logits.npy', restored, allow_pickle=False)
        # Internal, controlled artifacts only. No reporting until all 24 runs and gates are sealed.
        analysis = validation_analysis(self.valid.labels.numpy(), restored)
        io.once(self.output / 'validation_analysis.json', analysis)
        scores = probabilities(restored)
        with (self.output / 'validation_predictions.csv').open('x', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['sample_id', 'split', 'label', 'logit', 'probability', 'prediction_fixed_0_5', 'prediction_validation_macro_f1'])
            for sid, y, logit, score in zip(self.data.valid.sample_ids, self.valid.labels.tolist(), restored.tolist(), scores.tolist()):
                writer.writerow([sid, 'validation', y, logit, score, int(score >= .5), int(score >= analysis['selected_threshold'])])
        io.once(self.output / 'thresholds.json', {'analysis': analysis, 'rule_id': analysis['rule_id'],
                 'checkpoint_content_sha256': checkpoint['state']['model_sha256'],
                 'checkpoint_file_sha256': io.sha(self.output / 'best.pt'),
                 'validation_logits_sha256': io.sha(self.output / 'best_validation_logits.npy'),
                 'validation_predictions_sha256': io.sha(self.output / 'validation_predictions.csv'), 'test_exported': False})
        files = {p.name: io.sha(p) for p in sorted(self.output.iterdir()) if p.is_file()}
        io.once(self.output / 'completion.json', {'status': 'COMPLETE_REPLICATE_GATE_PENDING',
                 'identity': {**self.context['identity'], 'replicate': self.replicate}, 'optimizer_steps': 1000,
                 'selected_epoch': selected, 'best_global_step': selected * 200,
                 'best_model_sha256': checkpoint['state']['model_sha256'],
                 'best_projector_sha256': checkpoint['state']['projector_sha256'], 'artifacts': files, 'test_exported': False})
