# Stage 6 local code release audit

Status: **LOCAL_RELEASE_CANDIDATE_VALIDATED_STOPPED**. GitHub pushed: **false** by the author's explicit instruction. This is a local handoff, not a published release.

The candidate is a tracked-files-only export of source commit `4a546c35925109ae3e9eb252cc7b1f358e2943dd` (tree `b176026bfee1b9fb9b69d9dc43b1a7386b3d4a45`). All 110 exported files remain byte-identical. No scientific implementation, prompt, schema, configuration, threshold, checkpoint, result cell, or method identity was changed. The 109 entries in the inherited `manifests/SHA256SUMS` pass verification.

| Check | Result |
|---|---|
| Imports from this independent candidate | PASS |
| CPU unit and invented-input synthetic tests | 62 passed |
| Paper table reproduction | PASS; existing cells only, including all 48 primary rows |
| Figures 3–7 reproduction | PASS; 428 existing source-value bindings |
| Conservative source scan | PASS; no unresolved findings |
| Independent path/content/artifact scan | PASS; see `SECRET_SCAN.md` |
| Original source files and inherited seal | PASS; 110 unchanged files / 109 sealed entries |
| Delivered Git metadata or historical Git objects | None |
| Model execution, training, hosted requests, new metrics | None |
| GPU_USED / GPU_REQUIRED | false / false |

Validation used the existing CPU environment with model-library offline flags; it did not download or execute a model. Rendered tables/figures, test scratch files, environment caches, and execution logs were kept outside this handoff. The distributed final-result CSVs retain their original full precision and all adverse outcomes.

The unchanged Stage 5.6 `manifests/release_manifest.json` and `docs/RELEASE_CANDIDATE_AUDIT.md` retain their historical authentication-blocked status. They are provenance, not the current Stage 6 authorization or proof of publication. This Stage 6 audit adds a local-only status without rewriting them. References to preserved Legacy tags in the inherited README concern the source repository; this exported folder contains no Git history.

No LICENSE was present in the tracked source, and no license has been invented. Licensing and any later public-hosting decision remain with the authors. Raw review data, sample-level provider caches, checkpoints, and model weights are not distributed. Exact model/evidence reproduction still requires the original lawful inputs and first-pass cache; CPU synthetic tests do not establish full-model cross-device determinism.

The new receipts and `manifests/SHA256SUMS_STAGE6` are additive. They neither replace nor retrospectively alter the inherited source seal. Stop after this local handoff; no publication, model work, or experimental development is authorized by this audit.
