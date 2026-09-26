# Stage 6 release scan

Result: **PASS**; unresolved findings: **0**.

Two checks were applied. The inherited conservative source scanner was run unchanged, including its exact-line, SHA-bound adjudications. An independent all-file scan then checked the final delivered tree for machine-specific absolute paths, local account identifiers, private host/address strings, credential material, raw-review table fields, disallowed binary/model artifacts, and temporary/Git/cache directories.

The source scanner retains 10 pre-existing lexical matches, all confined to detector pattern literals or adjudication-category metadata. These are already resolved by exact-line source adjudications; no detector rule or adjudication was weakened for this export. No sensitive matched value is logged or included in this report.

The independent scan found no credential content, private machine location, local username, raw review table, weights/checkpoints, private logs, or build/cache artifact. The final folder has no `.git` directory or pointer. Temporary scanner metadata and generated validation artifacts were kept outside the candidate and are not part of the delivery.

These checks cover the delivered files, not unrelated local research archives. Public scientific provider/documentation URLs and inherited public repository provenance are not private machine addresses. The identifying repository provenance remains separate from the anonymous manuscript; this audit does not authorize adding it to the manuscript.

See `manifests/stage6_scan_summary.json` for counts and `manifests/SHA256SUMS_STAGE6` for the delivered-file inventory. Scanner execution did not contact a provider or read research labels/predictions.
