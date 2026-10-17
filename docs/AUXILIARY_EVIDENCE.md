# Auxiliary evidence and direct prediction

M2 supplies eight deterministic text statistics to the additive classification side head. M3 supplies six parsed Flash-derived numerical cues. The core and side head are trained jointly. Cues do not replace the observed-label mask or directly enter mining/projector construction.

M4 is a shared zero-shot predictor. Few-shot uses two observed genuine and two observed fake training examples from the corresponding protocol and fixed seed mask, ordered by the frozen selection rule. No hidden label, validation result or test outcome selects examples.

The executed API sources, prompts, schema, parser and task-identity rules are indexed in [canonical/README.md](../canonical/README.md). The model alias is `deepseek-flash`, endpoint `https://api.deepseek.com/responses`. Historical provider responses are not included. New responses cannot be assumed to reproduce an immutable model snapshot.

Invalid M3 cues use neutral placeholders with validity zero; valid all-neutral cues remain valid. Direct missing-score fallback is neutral 0.5 with an explicit missingness flag. Keep each executed runner's declared failure and retry rules; do not merge different prompts, example contexts or parameter sets on review text alone.

Credentials must be supplied privately by the person running an API job. No secret-loading deployment helper, key, raw API response, billing log or response cache is included in this release.
