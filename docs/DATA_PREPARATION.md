# Dataset preparation

The current four-dataset distribution, licenses, exact splits and reconstruction instructions are in [data/README.md](../data/README.md).

The original public `scripts/prepare_data.py` adapter accepts the historical two-dataset original-processed packages. It is not an upstream downloader and must not be used to claim that an arbitrary new split matches the paper. The current data directory records all four frozen cleaned split identities.

`scripts/prepare_masks.py` preserves the observed-label rules: Protocol A observes all genuine and 20% fake training labels; Protocol B observes 20% of each class. Use the prescribed seeds 42, 2024 and 2025, source row order and split identities. The released execution snapshots preserve the corresponding mask checks. No label information from validation or test is used to choose few-shot examples.
