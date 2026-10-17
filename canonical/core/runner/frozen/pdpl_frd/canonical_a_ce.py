"""Frozen CE engine with authorized remaining-A dataset/seed identity plumbing."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from .canonical_a_data import load_inputs, BalancedKnownSampler, replay_indices, input_relative_paths
from .canonical_ce_runtime import SharedCEModel, ProjectReadAudit
from .model import TransformerTextEncoder
from .canonical_evaluation import probabilities, operating_metrics, validation_analysis
from .canonical_runtime import (TokenizedView, configure, environment_record, file_sha256,
                                json_bytes, verify_model_cache, write_json)
from .losses import supervised_ce_loss
from .reproducibility import state_sha256, rng_state_snapshot


REPS=('replicate_1','replicate_2')
METHODS=('ce_known_label_balanced','ce_replay')

class ReplayCursor:
    def __init__(self, rows):
        self.rows=rows;self.steps=0
    def next(self):
        row=self.rows[self.steps];self.steps+=1
        if row['optimizer_step']!=self.steps:raise ValueError('Unordered sealed replay')
        return row
    def state_dict(self):
        return {'sampler':'sealed_replay_no_rng','steps':self.steps}


class CEEngine:
    def __init__(self, model, train, valid, inputs, common, method, replicate, output, context, device, audit=None):
        if method not in METHODS or replicate not in REPS:raise ValueError('Invalid CE identity')
        self.model=model.to(device);self.train=train;self.valid=valid;self.inputs=inputs
        self.common=common;self.method=method;self.replicate=replicate;self.output=Path(output)
        self.context=context;self.device=torch.device(device);self.audit=audit;self.global_step=0
        self.optimizer=torch.optim.AdamW(model.parameters(),lr=common['learning_rate'],weight_decay=common['weight_decay'])
        self.sampler=BalancedKnownSampler(inputs.train,context['seed']) if method==METHODS[0] else ReplayCursor(inputs.source_trace)
        self.replay_map={sid:i for i,sid in enumerate(inputs.train.sample_ids)} if method==METHODS[1] else None

    def state(self):
        return {'model_sha256':state_sha256(self.model.state_dict()),
                'optimizer_sha256':state_sha256(self.optimizer.state_dict()),
                'rng_sha256':state_sha256(rng_state_snapshot()),
                'sampler_sha256':state_sha256(self.sampler.state_dict()),'optimizer_steps':self.global_step}

    @torch.no_grad()
    def validation_logits(self):
        self.model.eval();rows=[];size=self.common['evaluation_batch_size']
        for start in range(0,len(self.inputs.valid),size):
            idx=np.arange(start,min(start+size,len(self.inputs.valid)))
            rows.append(self.model(self.valid.batch(idx,self.device)).detach().cpu().numpy())
        logits=np.concatenate(rows)
        if not np.isfinite(logits).all():raise FloatingPointError('Non-finite validation logits')
        return logits

    def train_step(self, epoch, step):
        self.model.train()
        if self.method==METHODS[0]:
            idx=self.sampler.sample()
            labels=[int(self.inputs.train.observed_labels[i]) for i in idx]
            if labels!=[0]*16+[1]*16:raise ValueError('A1 balanced observed-only batch mismatch')
            sampling={'epoch':epoch,'epoch_step':step,'optimizer_step':self.global_step+1,
                      'original_indices':[int(self.inputs.original_indices[i]) for i in idx],
                      'input_sample_ids':[self.inputs.train.sample_ids[i] for i in idx],
                      'observed_targets':labels,'ce_mask':[True]*32,'input_order':'R16_then_K16'}
        else:
            sampling=self.sampler.next()
            if (sampling['epoch'],sampling['epoch_step'])!=(epoch,step):raise ValueError('Replay epoch/step mismatch')
            idx=np.asarray([self.replay_map[sid] for sid in sampling['input_sample_ids']],dtype=np.int64)
        targets=self.train.labels[torch.as_tensor(idx)].to(self.device)
        if targets.detach().cpu().tolist()!=sampling['observed_targets']:raise ValueError('Replay target mismatch')
        if sampling['ce_mask']!=[v>=0 for v in sampling['observed_targets']]:raise ValueError('CE mask mismatch')
        # One mixed32 CE forward. No private path, mining or extra RNG consumption.
        logits=self.model(self.train.batch(idx,self.device))
        loss=supervised_ce_loss(logits,targets)
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite CE loss; no fallback or tuning')
        self.optimizer.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),self.common['max_grad_norm'],error_if_nonfinite=True)
        self.optimizer.step();self.global_step+=1
        return sampling,{'epoch':epoch,'epoch_step':step,'optimizer_step':self.global_step,
                         'loss':float(loss.detach().cpu()),'ce':float(loss.detach().cpu()),
                         'gradient_norm_before_clip':float(norm.detach().cpu()),'input_rows':32,
                         'CE_unmasked_rows':sum(sampling['ce_mask']),
                         'unlabeled_masked_rows':sum(v<0 for v in sampling['observed_targets']),
                         'projection_preference_RC_disentanglement':'not_applicable'}

    def fit(self):
        self.output.mkdir(parents=True,exist_ok=False)
        identity={'method':self.method,'replicate':self.replicate,'dataset':self.context['dataset'],'seed':self.context['seed'],'line':'A'}
        write_json(self.output/'run_config.json',{'identity':identity,'common':self.common,'context':self.context})
        init=self.model.initialization_hashes()
        if init['shared_path_sha256']!=self.inputs.provenance['shared_initialization_sha256']:
            raise ValueError('CE shared initialization differs from frozen A3')
        if 'optimizer_defaults' in self.inputs.provenance and json.loads(json_bytes(self.optimizer.defaults))!=self.inputs.provenance['optimizer_defaults']:
            raise ValueError('CE optimizer defaults differ from A3')
        write_json(self.output/'initialization.json',{**init,'state_before_training':self.state(),
                   'optimizer_defaults':self.optimizer.defaults,'supervised_warmup':'not_applicable',
                   'matches_A3_shared_initialization':True})
        best=-1.;selected=None
        try:
            with (self.output/'sampling_trajectory.jsonl').open('xb') as samples,(self.output/'training_trajectory.jsonl').open('xb') as trajectory:
                for epoch in range(1,self.common['epochs']+1):
                    started=time.monotonic()
                    for step in range(1,self.common['optimizer_steps_per_epoch']+1):
                        sample,metrics=self.train_step(epoch,step)
                        samples.write(json_bytes(sample));trajectory.write(json_bytes(metrics))
                        if step%20==0:
                            samples.flush();trajectory.flush()
                            print(f'{self.method} {self.replicate} epoch {epoch}: {self.global_step}/1000 loss={metrics["loss"]:.7f}',flush=True)
                    samples.flush();trajectory.flush();os.fsync(samples.fileno());os.fsync(trajectory.fileno())
                    state=self.state();logits=self.validation_logits()
                    metric=operating_metrics(self.valid.labels.numpy(),probabilities(logits),.5)
                    np.save(self.output/f'epoch_{epoch}_validation_logits.npy',logits,allow_pickle=False)
                    write_json(self.output/f'epoch_{epoch}_state.json',state)
                    write_json(self.output/f'epoch_{epoch}_validation.json',metric)
                    if metric['macro_f1']>best:
                        best=metric['macro_f1'];selected=epoch
                        checkpoint={'model':self.model.state_dict(),'optimizer':self.optimizer.state_dict(),
                                    'sampler':self.sampler.state_dict(),'RNG':rng_state_snapshot(),'epoch':epoch,'state':state}
                        temp=self.output/'best.pending.pt';torch.save(checkpoint,temp);os.replace(temp,self.output/'best.pt')
                        write_json(self.output/f'epoch_{epoch}_best_saved.json',{'sha256':file_sha256(self.output/'best.pt'),'state':state})
                    print(f'{self.method} {self.replicate} epoch {epoch} completed in {time.monotonic()-started:.1f}s; validation Macro-F1@.5={metric["macro_f1"]:.9f}',flush=True)
            if self.global_step!=self.common['total_optimizer_steps']:raise ValueError('Incomplete full budget')
            write_json(self.output/'final_state.json',self.state())
            ck=torch.load(self.output/'best.pt',map_location=self.device,weights_only=False)
            self.model.load_state_dict(ck['model'])
            if state_sha256(self.model.state_dict())!=ck['state']['model_sha256']:raise ValueError('Restored best model differs')
            if state_sha256(ck['optimizer'])!=ck['state']['optimizer_sha256']:raise ValueError('Saved optimizer differs')
            restored=self.validation_logits()
            if not np.array_equal(restored,np.load(self.output/f'epoch_{selected}_validation_logits.npy',allow_pickle=False)):
                raise ValueError('Restored best validation logits differ')
            np.save(self.output/'best_validation_logits.npy',restored,allow_pickle=False)
            analysis=validation_analysis(self.valid.labels.numpy(),restored)
            write_json(self.output/'validation_analysis.json',analysis)
            with (self.output/'validation_predictions.csv').open('x',newline='',encoding='utf-8') as f:
                writer=csv.writer(f);writer.writerow(['sample_id','split','label','logit','probability','prediction_fixed_0_5','prediction_validation_macro_f1','replicate','checkpoint_content_hash'])
                for sid,label,logit,score in zip(self.inputs.valid.sample_ids,self.valid.labels.tolist(),restored.tolist(),probabilities(restored).tolist()):
                    writer.writerow([sid,'validation',label,logit,score,int(score>=.5),int(score>=analysis['selected_threshold']),self.replicate,ck['state']['model_sha256']])
            write_json(self.output/'thresholds.json',{'identity':identity,'analysis':analysis,'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
                       'run_config_sha256':file_sha256(self.output/'run_config.json'),
                       'validation_predictions_sha256':file_sha256(self.output/'validation_predictions.csv'),
                       'validation_logits_sha256':file_sha256(self.output/'best_validation_logits.npy'),
                       'validation_labels_sha256':state_sha256(self.valid.labels),
                       'checkpoint_content_sha256':ck['state']['model_sha256'],'checkpoint_file_sha256':file_sha256(self.output/'best.pt'),
                       'test_exported':False})
            trace_hash=file_sha256(self.output/'sampling_trajectory.jsonl')
            if self.method==METHODS[1]:
                expected=self.context['sampling_source']['trajectory_sha256']
                if trace_hash!=expected:raise ValueError('A2 actual replay differs from paired sealed A3 trajectory')
            write_json(self.output/'sampling_manifest.json',{'identity':identity,'sealed':True,'optimizer_steps':self.global_step,
                       'sampling_trajectory_sha256':trace_hash,'source':self.context['sampling_source'],
                       'mask_sha256':self.inputs.provenance['mask_sha256']})
            write_json(self.output/'file_access_audit.json',self.audit.record() if self.audit else {'synthetic_fixture':True})
            artifacts={p.name:file_sha256(p) for p in sorted(self.output.iterdir()) if p.is_file()}
            write_json(self.output/'completion.json',{'status':'COMPLETE_CE_REPLICATE_GATE_PENDING','identity':identity,
                       'optimizer_steps':self.global_step,'selected_epoch':selected,'best_model_sha256':ck['state']['model_sha256'],
                       'artifacts':artifacts,'test_exported':False,'anomalies':[]})
        except Exception as exc:
            write_json(self.output/'failure.json',{'type':type(exc).__name__,'message':str(exc),
                       'optimizer_steps_completed':self.global_step,'action':'STOP_NO_OTHER_CONFIGS'})
            raise


def sampling_source(prov, method, replicate, seed):
    if method==METHODS[0]:return {'kind':'independent_balanced_known_labels','seed':seed}
    return {'method':'paper_spec_pdpl','replicate':replicate,
            'trajectory_sha256':prov['source_sampling_trajectory_sha256'],'completed_A3_seal_verified':True,
            'source_binding':{'completed_evidence_seal_sha256':prov['completed_a3_evidence_seal_sha256'],
                              'gate_report_sha256':prov['source_gate_report_sha256'],
                              'runtime_manifest_sha256':prov['source_runtime_manifest_sha256'],
                              'input_files':prov['actual_input_files']}}


def run_one(snapshot, job_dir, method, replicate, job_manifest_sha256):
    from .canonical_a_stage import ROOT, STAGE, read_json, verify_runtime, verify_job_manifest, output_base
    sys.dont_write_bytecode=True
    if method not in METHODS or replicate not in REPS:raise ValueError('Unauthorized CE identity')
    job_dir=Path(job_dir)
    if file_sha256(job_dir/'job_manifest.json')!=job_manifest_sha256:raise ValueError('External job seal mismatch')
    job_manifest=read_json(job_dir/'job_manifest.json')
    descriptor=read_json(job_dir/'job_descriptor.json')
    manifest=read_json(STAGE/'runtime_manifest.json')
    output=output_base(descriptor['dataset'],descriptor['seed'])/method/replicate
    allowed=[ROOT/e['path'] for e in manifest['source_files']]+[STAGE/'runtime_manifest.json',job_dir/'job_manifest.json',job_dir/'job_descriptor.json']
    allowed += [job_dir/p for p in input_relative_paths(method,replicate)]
    audit=ProjectReadAudit(ROOT,allowed,output);audit.install()
    config,_=verify_runtime(job_manifest['runtime_manifest_sha256'],sources_only=True)
    verify_job_manifest(job_dir,job_manifest_sha256,method,replicate)
    seed=descriptor['seed'];configure(seed)
    if not torch.cuda.is_available():raise RuntimeError('GPU required; no CPU performance substitution')
    inputs=load_inputs(job_dir,method,replicate,descriptor)
    if inputs.provenance['common_config']!=config['common_config'] or inputs.provenance['evaluation']!=config['evaluation']:
        raise ValueError('Prepared CE inputs differ from frozen common/evaluation')
    common=config['common_config']
    weights=verify_model_cache(snapshot,config['official_model_manifest'],common)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True)
    train,valid=[TokenizedView(v,tokenizer,common['max_length']) for v in (inputs.train,inputs.valid)]
    model=SharedCEModel(lambda:TransformerTextEncoder(str(snapshot),local_files_only=True),common['hidden_dim'],common['dropout'],seed)
    prov=inputs.provenance
    context={'execution_scope':'real_CE_GPU_gate','dataset':descriptor['dataset'],'seed':seed,
             'environment':environment_record(),'model_cache':weights,
             'stage_manifest_sha256':job_manifest['runtime_manifest_sha256'],
             'job_manifest_sha256':job_manifest_sha256,'job_descriptor_sha256':file_sha256(job_dir/'job_descriptor.json'),
             'mask_sha256':prov['mask_sha256'],'expected_A3_shared_initialization':prov['shared_initialization_sha256'],
             'input_train_sha256':prov['runtime_train_sha256'],'input_validation_sha256':prov['runtime_valid_sha256'],
             'tokenized_train_sha256':train.fingerprint(),'tokenized_validation_sha256':valid.fingerprint(),
             'validation_labels_sha256':state_sha256(valid.labels),'validation_sample_ids':list(inputs.valid.sample_ids),
             'backbone_configuration':model.encoder.backbone.config.to_dict(),
             'sampling_source':sampling_source(prov,method,replicate,seed),'forward_order':'single_mixed32','mixed_precision':False,
             'projection_preference_RC_disentanglement':'not_applicable'}
    CEEngine(model,train,valid,inputs,common,method,replicate,output,context,'cuda',audit).fit()

