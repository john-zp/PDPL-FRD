"""Exact CE container and original sampler methods; generalized seed constructor in canonical_a_data."""
from dataclasses import dataclass
import numpy as np
from .canonical_data import ObservedDataset

@dataclass(frozen=True)
class CEInputs:
    train: ObservedDataset
    valid: ObservedDataset
    provenance: dict
    source_trace: object
    original_indices: tuple


class BalancedKnownSampler:
    """Frozen independent 16R+16K replacement sampling; RNG never resets per epoch."""
    def __init__(self, train, seed=42):
        if seed != 42 or train.unlabeled_indices().size:
            raise ValueError("Current A1 sampler requires seed42 and a known-only view")
        self.real, self.fake = train.known_real_indices(), train.known_fake_indices()
        if not len(self.real) or not len(self.fake):
            raise ValueError("Balanced CE requires both observed classes")
        self.rng, self.seed, self.steps = np.random.RandomState(seed), int(seed), 0

    def sample(self):
        result = np.concatenate((self.rng.choice(self.real, 16, replace=True), self.rng.choice(self.fake, 16, replace=True)))
        self.steps += 1
        return result.astype(np.int64)

    def state_dict(self):
        name, values, position, has_gauss, cached = self.rng.get_state()
        return {"sampler": "known_label_balanced_continuous_RandomState_v1", "seed": self.seed, "steps": self.steps,
                "rng_state": [name, values.tolist(), position, has_gauss, cached]}

    def load_state_dict(self, state):
        if state["sampler"] != "known_label_balanced_continuous_RandomState_v1" or state["seed"] != self.seed:
            raise ValueError("Balanced sampler state identity mismatch")
        name, values, position, has_gauss, cached = state["rng_state"]
        self.rng.set_state((name, np.asarray(values, dtype=np.uint32), position, has_gauss, cached))
        self.steps = int(state["steps"])
