# Study datasets

This directory binds the four datasets to the exact `mixed_dedup_v1` inputs used
in the study. It contains the nine permitted Amazon, Ott and DIFrauD CSVs, all
twelve split-ID tables, input checksums, and local preparation scripts. BFRD
review text and row-level labels are obtained from its authors and reconstructed
locally. No predictions, experimental scores or LLM responses are included.

| Dataset | Train | Validation | Test | Dataset terms | Included here |
|---|---:|---:|---:|---|---|
| Amazon CG/OR | 32,318 | 4,043 | 4,044 | CC BY 4.0 | Exact cleaned CSVs |
| BFRD Bengali | 7,225 | 902 | 906 | Author-linked source: CC BY-NC-ND 4.0 | Split IDs and reconstruction script |
| Ott v1.4 | 1,276 | 160 | 160 | CC BY-NC-SA 3.0 | Exact cleaned CSVs |
| DIFrauD-Product | 16,773 | 2,097 | 2,098 | MIT | Exact cleaned CSVs |

The terms in each dataset folder apply to its data; a repository software
license does not replace them. The Ott derivative remains noncommercial and
share-alike. Dataset authors do not endorse this release.

## Sources and versions

- **Amazon CG/OR:** Amin Farhan (2024), *Fake online reviews detection using
  advanced machine Learning*, [Zenodo 13444249](https://zenodo.org/records/13444249),
  DOI [10.5281/zenodo.13444249](https://doi.org/10.5281/zenodo.13444249), file
  `cs-103459-fake_reviews_dataset.csv`. The deposit declares
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Its 40,432 source records match the study's pre-clean text, labels, rating and
  category content. `CG` maps to fake=1; `OR` maps to genuine=0. The retained
  `product_id` column contains source categories, not verified product identities.
- **BFRD Bengali:** G. M. Shahariar, Md. Tanvir Rouf Shawon, Faisal Muhammad Shah,
  Mohammad Shafiul Alam and Md. Shahriar Mahbub (2024), *Bengali fake reviews:
  A benchmark dataset and detection system*,
  [Neurocomputing 592, 127732](https://doi.org/10.1016/j.neucom.2024.127732).
  The [author repository](https://github.com/shahariar-shibli/Bengali-Fake-Reviews-A-Benchmark-Dataset-and-Detection-System)
  links to the [author's Hugging Face dataset](https://huggingface.co/datasets/shawon95/Bengali-Fake-Review-Dataset),
  which declares [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
  The matching source revision is `dc5cfbb420f93742d41053d2bd8f1d5ac3360635`.
  These are the 9,049 original food reviews, with no augmentation or translation
  added by this study. The author CSV convention is **fake=0/non-fake=1**; the
  study converts it to **fake=1/genuine=0**. Because redistribution of the
  modified study version is not established under the no-derivatives terms,
  its review text and labels are not bundled.
- **Ott:** *Deceptive Opinion Spam Corpus v1.4*, Myle Ott, Yejin Choi, Claire
  Cardie and Jeffrey T. Hancock; cite the
  [positive-review paper (2011)](https://aclanthology.org/P11-1032/) and
  [negative-review paper (2013)](https://aclanthology.org/N13-1053/).
  The retained `op_spam_v1.4.zip` archive includes the reproduced
  [CC BY-NC-SA 3.0 license](revision_clean/ott_op_spam_corpus/LICENSE).
  The historic [author download](https://myleott.com/op_spam_v1.4.zip) may be
  unavailable. The study uses its saved 80/10/10 shuffle followed by cleaning,
  not the corpus's official folds. The old downloader traversed files without
  sorting; rerunning that downloader on another machine need not recover these
  splits. Use the supplied exact CSVs. Hotel/author-disjointness is not claimed.
- **DIFrauD-Product:** Dainis A. Boumber, Fatima Zahra Qachfar and Rakesh Verma
  (2024), [*Domain-Agnostic Adapter Architecture for Deception Detection:
  Extensive Evaluations with the DIFrauD Benchmark*](https://aclanthology.org/2024.lrec-main.468/).
  Only `product_reviews` from
  [difraud/difraud](https://huggingface.co/datasets/difraud/difraud) is used.
  The three retained upstream JSONLs are byte-identical to revision
  `aaaf94b336c563a14806bb4f3f58727bed9ed8d4`; the source card explicitly declares
  MIT for the dataset. Its upstream stratified 80/10/10 seed-42 membership was
  retained, then study deduplication removed three records. It is a separate
  corpus from Amazon CG/OR.

Machine-readable source URLs and hashes are in [metadata/sources.json](metadata/sources.json).

## Use and verify

Run from this directory, or prefix these paths with its repository location:

```bash
python scripts/verify_data.py
```

This checks the nine bundled files against the frozen input hashes. Use
`revision_clean` as the data root for those three datasets.

For BFRD, acquire these two files under their applicable terms and keep them in
a local directory outside version control:

- [fake.csv at the pinned source revision](https://huggingface.co/datasets/shawon95/Bengali-Fake-Review-Dataset/resolve/dc5cfbb420f93742d41053d2bd8f1d5ac3360635/fake.csv)
- [non-fake.csv at the pinned source revision](https://huggingface.co/datasets/shawon95/Bengali-Fake-Review-Dataset/resolve/dc5cfbb420f93742d41053d2bd8f1d5ac3360635/non-fake.csv)

```bash
python scripts/reconstruct_bfrd.py --source /path/to/author_bfrd --check-only
python scripts/reconstruct_bfrd.py --source /path/to/author_bfrd --output /path/to/local_data
```

The script matches full text hashes, restores the saved membership/order and
provenance, maps the documented labels, and requires each resulting CSV to have
the exact frozen SHA-256 before writing. It never resplits data or overwrites an
existing split. Output is `/path/to/local_data/bfrd_bengali/{train,valid,test}.csv`.
Copy the other three included dataset folders into that local data root if a
single four-dataset root is needed. Keep reconstructed BFRD outputs local.

## Preparation and masks

The unchanged executed functions are in [scripts/mixed_dedup_v1.py](scripts/mixed_dedup_v1.py);
[metadata/preprocessing.json](metadata/preprocessing.json) records their original
source file and AST hashes. They operate on previously prepared splits:

```bash
python scripts/prepare_clean_data.py --source /path/to/original_processed --output /path/to/new_clean_data
```

The duplicate key uses Unicode NFKC, casefolding and collapsed whitespace while
retaining punctuation. Conflicting-label groups and empty keys are removed.
Other duplicate groups keep test before validation before train, breaking ties
by original row. Retained review strings, split membership and row order stay
unchanged. The original processed checksums and all twelve final CSV checksums
are in [metadata/data_manifest.json](metadata/data_manifest.json).

Each `splits/<dataset>/<split>.csv` contains the exact ordered sample IDs,
original split/row and text SHA-256; it contains no review text or labels.

The study's 24 masks use seeds 42, 2024 and 2025. Protocol A observes all genuine
labels and 20% of fake labels; Protocol B observes 20% of each class. Each class
uses its own NumPy `RandomState(seed)` shuffle, Python `round`, and sorted selected
indices. Fake membership is identical between A and B. Counts and content/file
hashes are recorded in [metadata/split_and_mask_identity.json](metadata/split_and_mask_identity.json).
Use the repository's canonical mask preparation command with your local data;
mask memberships remain local because they encode observed class information.
