# DIFrauD product_reviews

Source: [difraud/difraud](https://huggingface.co/datasets/difraud/difraud), revision
`aaaf94b336c563a14806bb4f3f58727bed9ed8d4`, `product_reviews` subset.
Please cite Dainis A. Boumber, Fatima Zahra Qachfar and Rakesh Verma (2024),
[*Domain-Agnostic Adapter Architecture for Deception Detection: Extensive
Evaluations with the DIFrauD Benchmark*](https://aclanthology.org/2024.lrec-main.468/).

The source dataset card explicitly declares MIT for the dataset. This release
retains that declaration and the [MIT terms](LICENSE.txt). The source card refers
to `LICENSE.txt`, but that file and a separate copyright line are absent from
the pinned upstream file tree; no copyright year or owner notice is invented here.
This data license is independent of the repository software license.

Changes: upstream train/validation/test JSONL records were converted to CSV;
the existing source split order and binary label semantics (1=deceptive,
0=truthful) were preserved. Study `mixed_dedup_v1` cleaning removed three
duplicates and added provenance fields. Retained text is unchanged from the
study's original processed CSVs. Source authors do not endorse this adaptation.
