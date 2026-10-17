# Method identities

| Paper name | Retained code identity |
|---|---|
| PDPL (text-only; M1) | Canonical Original Paper-Spec PDPL; `a3` under A and `b2` under B |
| Supervised CE | `a1` / `b1` |
| CE-replay | `a2`, using the matching completed PDPL trajectory |
| PDPL-WGM | `revised_v1`; warm-up, eligibility gating and capacity-limited mining |
| M2 / M3 | Statistical / Flash numerical evidence through the auxiliary classification side head |
| M4 / Few-shot | Direct scores from the frozen prompts; separate from PDPL training |
| USB PseudoLabel | Executed pseudo-label engine indexed in `canonical/README.md` |

The current four component ablations use `no_mining`, `no_disentanglement`, `no_preference_loss`, and `no_reward_calibration`. They must not be substituted with the earlier `static_q`, `no_projection`, `no_preference`, or `no_orthogonality` experiment series.

Removing mining also changes known-fake CE exposure and the projector reference. Removing disentanglement changes the fake-aware branch, orthogonality, projection and mining representation together. Removing preference retains Q sampling. Removing reward calibration retains the preference objective. These are implemented compound configurations, not independent causal estimates.

Scientific filenames and recorded IDs are not renamed to match newer display names. See [Legacy differences](LEGACY_DIFFERENCES.md) for the older initial implementation. Its results do not establish the performance of current M1, M3 or PDPL-WGM.
