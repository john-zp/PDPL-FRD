"""Frozen classification-logit auxiliary heads and deterministic M2 features.

These modules do not wrap, alter or invoke PDPL mining/projection/preference/RC.
The training adapter owns explicit consumers: augmented CE/classification only;
preference must retain the original core credibility and classifier parameters.
No API, cache, dataset, label, checkpoint or file access occurs in this module.
"""
from numbers import Integral
import re
from typing import Iterable, List

import numpy as np
import torch
from torch import nn


CUE_KEYS = (
    'deception_likelihood', 'genericness', 'experiential_specificity',
    'promotional_tone', 'template_repetition', 'internal_inconsistency',
)
STAT_FEATURE_NAMES = (
    'capped_token_count_over_256', 'exclamation_character_rate',
    'question_character_rate', 'uppercase_character_rate',
    'lower_token_type_token_ratio', 'absolute_term_token_rate',
    'hedge_term_token_rate', 'contains_received_token_substring',
)
INPUT_DIMS = {'M2': 8, 'M3': 6}
PARAMETER_COUNTS = {'M2': 161, 'M3': 129}
FROZEN_TRAINING_SEEDS = (42, 2024, 2025)
FEATURE_SOURCE_LEGACY_DATA_SHA256 = '1c6c22ca280adf4466389376289e58fc10754ad8cec65be9db8d7402d02c53ff'
PROPOSAL_SHA256 = 'dd689f8e1561ba4aa5c4631d7cfd937be03b9ac2467bd73b090230bd38e229f6'


# These two function bodies and signatures are identical to the frozen source.
# They provide statistical features only, with no Legacy model or mining import.
def build_review_signal_features(texts: Iterable[str]) -> np.ndarray:
    """Lightweight review-quality signals used as local stand-ins for LLM-enhanced cues."""
    rows = []
    absolute_terms = {"perfect", "best", "worst", "amazing", "miracle", "everyone", "always", "never", "guaranteed"}
    hedge_terms = {"maybe", "almost", "slightly", "somewhat", "probably", "decent", "expected"}
    for text in texts:
        s = str(text)
        toks = simple_tokenize(s)
        n_tok = max(1, len(toks))
        n_chars = max(1, len(s))
        lower_toks = [t.lower() for t in toks]
        rows.append(
            [
                min(n_tok / 256.0, 1.0),
                sum(1 for c in s if c == "!") / n_chars,
                sum(1 for c in s if c == "?") / n_chars,
                sum(1 for c in s if c.isupper()) / n_chars,
                len(set(lower_toks)) / n_tok,
                sum(1 for t in lower_toks if t in absolute_terms) / n_tok,
                sum(1 for t in lower_toks if t in hedge_terms) / n_tok,
                float(any("received" in t for t in lower_toks)),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def simple_tokenize(text: str) -> List[str]:
    text = str(text).lower()
    return re.findall(r"[\w']+|[^\w\s]", text, flags=re.UNICODE)


class AuxiliaryLogitHead(nn.Module):
    """Frozen M2/M3 input-dim -> 16 -> 1 additive classification side head.

Construction is CPU float32 inside its own CPU RNG fork, using the run's frozen
training seed. Moving this module to the core device is the caller's task. The
forward result is an increment, not the core fake logit or credibility score.
"""
    def __init__(self, method: str, seed: int):
        super().__init__()
        if method not in INPUT_DIMS:
            raise ValueError('AUXILIARY_METHOD_MUST_BE_M2_OR_M3')
        if isinstance(seed, bool) or not isinstance(seed, Integral) or int(seed) not in FROZEN_TRAINING_SEEDS:
            raise ValueError('AUXILIARY_SEED_OUTSIDE_FROZEN_GRID')
        self.method = method
        self.input_dim = INPUT_DIMS[method]
        self.training_seed = int(seed)
        with torch.random.fork_rng(devices=[]):
            # CPU generator only; do not reset or initialize CUDA generators.
            torch.random.default_generator.manual_seed(self.training_seed)
            self.hidden = nn.Linear(self.input_dim, 16, bias=True, device='cpu', dtype=torch.float32)
            self.activation = nn.GELU()
            self.output = nn.Linear(16, 1, bias=True, device='cpu', dtype=torch.float32)
            with torch.no_grad():
                self.hidden.bias.zero_()
                self.output.weight.zero_()
                self.output.bias.zero_()
        self.initialization_protocol = {
            'id': 'frozen_auxiliary_classification_side_head_cpu_rng_v1',
            'method': method, 'seed': self.training_seed, 'input_dim': self.input_dim,
            'hidden_dim': 16, 'activation': 'GELU_exact',
            'hidden_weight': 'PyTorch_Linear_default_uniform_plus_minus_1_over_sqrt_input_dim',
            'hidden_bias': 'ZERO', 'output_weight': 'ZERO', 'output_bias': 'ZERO',
            'dtype': 'float32', 'construction_device': 'cpu', 'rng_fork_devices': [],
            'outer_cpu_rng_restored': True, 'cuda_rng_not_touched': True,
            'parameter_count': PARAMETER_COUNTS[method],
            'cue_valid_is_trainable_input': False,
        }
        if sum(parameter.numel() for parameter in self.parameters()) != PARAMETER_COUNTS[method]:
            raise RuntimeError('AUXILIARY_PARAMETER_COUNT_MISMATCH')

    def _validate_inputs(self, cues: torch.Tensor, cue_valid):
        if not torch.is_tensor(cues) or cues.ndim != 2 or cues.shape[1] != self.input_dim:
            raise ValueError('AUXILIARY_CUES_REQUIRE_BATCH_BY_FROZEN_DIMENSION')
        if cues.dtype != torch.float32 or self.hidden.weight.dtype != torch.float32:
            raise ValueError('AUXILIARY_INPUT_AND_PARAMETERS_REQUIRE_FLOAT32')
        if cues.device != self.hidden.weight.device:
            raise ValueError('AUXILIARY_CUE_AND_HEAD_DEVICE_MISMATCH')
        if cues.requires_grad:
            raise ValueError('AUXILIARY_CUES_MUST_BE_CONSTANT')
        if not torch.isfinite(cues).all() or not ((cues >= 0) & (cues <= 1)).all():
            raise ValueError('AUXILIARY_CUE_VALUES_MUST_BE_FINITE_IN_UNIT_INTERVAL')
        if cue_valid is None:
            if self.method == 'M3':
                raise ValueError('M3_EXPLICIT_CUE_VALID_REQUIRED')
            return torch.ones(cues.shape[0], device=cues.device, dtype=torch.bool)
        if not torch.is_tensor(cue_valid) or cue_valid.shape != (cues.shape[0],):
            raise ValueError('CUE_VALID_REQUIRE_ONE_VALUE_PER_SAMPLE')
        if cue_valid.device != cues.device or cue_valid.requires_grad:
            raise ValueError('CUE_VALID_MUST_BE_CONSTANT_ON_CUE_DEVICE')
        if cue_valid.dtype not in (torch.bool, torch.uint8, torch.int32, torch.int64, torch.float32):
            raise ValueError('CUE_VALID_UNSUPPORTED_DTYPE')
        if not ((cue_valid == 0) | (cue_valid == 1)).all():
            raise ValueError('CUE_VALID_MUST_BE_EXACT_BINARY')
        if self.method == 'M2' and not (cue_valid == 1).all():
            raise ValueError('M2_VALIDITY_MUST_ALWAYS_BE_ONE')
        return cue_valid.to(dtype=torch.bool)

    def forward(self, cues: torch.Tensor, cue_valid=None) -> torch.Tensor:
        valid = self._validate_inputs(cues, cue_valid)
        increment = self.output(self.activation(self.hidden(cues))).squeeze(-1)
        # An invalid M3 record contributes exactly zero and receives no head
        # gradient. Validity is a hard mask, never an extra learned feature.
        return torch.where(valid, increment, torch.zeros_like(increment))

    def augment(self, core_logit: torch.Tensor, cues: torch.Tensor, cue_valid=None) -> torch.Tensor:
        if not torch.is_tensor(core_logit) or core_logit.shape != (cues.shape[0],):
            raise ValueError('CORE_LOGIT_REQUIRE_ONE_VALUE_PER_SAMPLE')
        if core_logit.dtype != torch.float32 or core_logit.device != cues.device:
            raise ValueError('CORE_LOGIT_REQUIRE_MATCHED_FLOAT32_DEVICE')
        # Do not detach core_logit: augmented observed-label CE jointly trains
        # the shared encoder, semantic branch and core classifier.
        return core_logit + self.forward(cues, cue_valid)
