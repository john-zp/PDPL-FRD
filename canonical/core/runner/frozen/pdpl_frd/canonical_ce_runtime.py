"""Shared-only CE model and project file-access audit for frozen A1/A2."""
import os
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F

from .model import MLP, TransformerTextEncoder
from .reproducibility import state_sha256
from .canonical_runtime import SHARED_PREFIXES


class SharedCEModel(nn.Module):
    def __init__(self, encoder_factory, hidden_dim, dropout, seed):
        super().__init__()
        # Exactly the A3 shared construction, with no fake branch construction.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.encoder = encoder_factory()
            self.semantic_learner = MLP(self.encoder.output_dim, hidden_dim, hidden_dim, dropout)
            self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
                                            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        self.seed = seed

    def forward(self, batch):
        base = self.encoder(**{k:v for k,v in batch.items() if k in {'input_ids','attention_mask','token_type_ids'}})
        semantic = F.normalize(self.semantic_learner(base), p=2, dim=-1)
        return self.classifier(semantic).squeeze(-1)

    def initialization_hashes(self):
        state = self.state_dict()
        if any(not name.startswith(SHARED_PREFIXES) for name in state):
            raise ValueError('CE must contain only the shared A3 path')
        return {'shared_path_sha256':state_sha256(state), 'full_CE_model_sha256':state_sha256(state),
                'subtree_sha256':{prefix:state_sha256({k:v for k,v in state.items() if k.startswith(prefix)})
                                  for prefix in SHARED_PREFIXES},
                'shared_seed':self.seed,'private_PDPL_modules':'not_present',
                'construction_order':['encoder','semantic_learner','classifier'],
                'training_rng_restored_after_construction':True}


def make_ce_model(snapshot, common):
    return SharedCEModel(lambda:TransformerTextEncoder(str(snapshot),local_files_only=True),
                         common['hidden_dim'],common['dropout'],42)


class ProjectReadAudit:
    """Fail closed on project data access outside this method's sealed inputs.

    Libraries/model cache outside the project remain readable. For project files,
    allow only explicitly sealed source/config/input paths and this run's output.
    Audit starts before any input/config reading in the independent worker.
    """
    def __init__(self, root, allowed, output):
        self.root = Path(root).resolve()
        self.allowed = {Path(p).resolve() for p in allowed}
        self.output = Path(output).resolve()
        self.reads = set()
        self.denied = []

    def hook(self, event, args):
        if event != 'open' or not isinstance(args[0], (str,bytes,os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if not path.is_relative_to(self.root):
            return
        mode, flags = args[1], args[2]
        writing = (isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT))
        if path.is_relative_to(self.output):
            return
        # Imported bytecode only; source files themselves must be sealed.
        if not writing and path.suffix=='.pyc' and path.parent.name=='__pycache__':
            source=path.parent.parent/(path.name.split('.')[0]+'.py')
            if source in self.allowed:
                return
        if writing or path not in self.allowed:
            self.denied.append(str(path.relative_to(self.root)))
            raise PermissionError('CE project access outside allowed method view: '+str(path))
        self.reads.add(str(path.relative_to(self.root)).replace('\\','/'))

    def install(self):
        sys.addaudithook(self.hook)

    def record(self):
        return {'project_reads':sorted(self.reads),'denied_accesses':self.denied,
                'read_allowlist_enforced':True,'test_files_read':0,
                'scope':'project files; own output excluded; model cache and libraries external'}
