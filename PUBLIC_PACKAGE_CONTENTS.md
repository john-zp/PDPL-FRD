# Public package contents — local candidate

The folder contains 110 unchanged source-export files and eight additive Stage 6 audit/provenance files. It is an independent static handoff, without repository history or generated build output.

| Location | Included content |
|---|---|
| `README.md`, `CITATION.cff`, `.gitignore`, `.gitattributes` | Usage, citation placeholder, and repository conventions |
| `pyproject.toml`, `requirements.txt`, `requirements-lock.txt` | Packaging and environment specifications |
| `pdpl_frd/` | Canonical PDPL, Protocol A/B engines, natural CE/replay controls, separate Revised v1, M2/M3 side heads, M4/evaluation interfaces |
| `configs/` | Separate Protocol A, Protocol B, Revised v1 and auxiliary configurations |
| `prompts/` | Exact M3/M4 system/user templates and JSON schemas |
| `scripts/` | Local preparation, training/evaluation entry points, repeat comparison, existing-table/figure reproduction, release scanner |
| `tests/unit/`, `tests/synthetic/` | 62 CPU tests of the scientific contracts and portable adapters |
| `manifests/` | Source, model, initialization, mask, split, result, provenance and checksum identities |
| `results/final/` | Eight existing CSVs containing protocol statistics, final summaries/per-seed results, contrasts and post-run pool diagnostics |
| `docs/` | Data boundaries, reproduction instructions, method identities, historical discrepancies and paper-code crosswalk |

The eight result files are `dataset_protocol_statistics.csv`, `protocol_observed_counts.csv`, `final_test_results_all.csv`, `final_test_results_summary.csv`, `final_test_core_comparisons.csv`, `final_test_llm_comparisons.csv`, `mining_comparisons.csv`, and `revised_v1_eligibility_audit.csv`. Training-pool diagnostics remain identified separately from final test results.

The Stage 6 additions are this inventory, `LOCAL_CODE_RELEASE_AUDIT.md`, `SECRET_SCAN.md`, `README_RELEASE_CHECK.md`, and four files in `manifests/`: `stage6_export_provenance.json`, `stage6_local_validation_receipt.json`, `stage6_scan_summary.json`, `SHA256SUMS_STAGE6`.

Excluded: raw datasets/reviews, raw provider payloads and caches, private execution logs, local environment configuration, credentials, private machine addresses, checkpoints, model weights, temporary/build files and all Git metadata/history. No LICENSE is included because none was established in the source export.

This package does not itself make the repository public. The author will decide the later hosting, license, tag and citation metadata. Identifying repository information in inherited provenance must not be copied into an anonymous manuscript without an explicit anonymity decision.
