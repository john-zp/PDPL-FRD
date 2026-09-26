# Historical implementation differences

The historical implementation remains available in the repository's Legacy
submission tag. It is not the default implementation of the current paper.
Historical Legacy PDPL != Canonical Paper-Spec PDPL != Revised v1 != M2 != M3.
A historical name containing “LLM” does not establish genuine model-generated
auxiliary evidence.

| Item | Paper-Spec authority and public Canonical behavior | Historical implementation behavior | Consequence |
|---|---|---|---|
| Candidate count | floor progressive quota | round quota | Q size can differ at non-integer boundaries |
| Projection reference | K union previous Q | current newly selected Q in reference | Current selection can change the same round's geometry |
| CE targets | observed R/K only; U/Q stays -1 | pseudo-fake samples included as fake CE targets | Direct pseudo-label gradients differ |

These differences affect the learning process and may affect historical results.
Historical numbers must not be relabeled as Canonical results. The public release
retains provenance and unfavorable results without restoring Legacy as a default
or changing the manuscript to match historical code.

The Canonical math additionally makes the full-F SVD and instantaneous reward
calibration explicit. `canonical_runtime.CanonicalModel` bypasses the historical
constructor and constructs only the registered shared and private branches. The
old direct constructor is disabled in this release; its inherited forward
methods are unchanged and source-bound. The Legacy EMA calibrator is not exported.

M2 is the registered deterministic statistical feature extractor. M3 is genuine
DeepSeek Flash auxiliary numerical evidence with an additive classification-logit
side head, not representation concatenation. Revised v1 is a separately named
method revision with two declared changes; it is never presented as an
engineering bug fix.

## Source preservation

`manifests/core_source_provenance.json` records original module SHA256s, the sealed
manifest identities that bind them, and the public packaging transformations.
Core mathematical functions and engine class bodies are extracted unchanged.
Private one-off stage dispatchers were replaced by explicit portable file-path
arguments; credentials, research text, model weights and operational logs are not
part of this package.
