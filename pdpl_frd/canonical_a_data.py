"""Frozen known-label sampler for the three registered seeds."""
import numpy as np
from .canonical_ce_data import BalancedKnownSampler as _OriginalBalancedKnownSampler
SEEDS=(42,2024,2025)

class BalancedKnownSampler(_OriginalBalancedKnownSampler):
    """Only seed identity is generalized; all sampler methods are inherited."""
    def __init__(self, train, seed):
        if type(seed) is not int or seed not in SEEDS or train.unlabeled_indices().size:
            raise ValueError("A1 requires a frozen seed and a known-only view")
        self.real, self.fake = train.known_real_indices(), train.known_fake_indices()
        if not len(self.real) or not len(self.fake):
            raise ValueError("Balanced CE requires both observed classes")
        self.rng, self.seed, self.steps = np.random.RandomState(seed), int(seed), 0
