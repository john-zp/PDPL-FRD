# Deceptive Opinion Spam Corpus v1.4

Source authors: Myle Ott, Yejin Choi, Claire Cardie and Jeffrey T. Hancock.
Source papers: [Ott et al. (2011)](https://aclanthology.org/P11-1032/) and
[Ott et al. (2013)](https://aclanthology.org/N13-1053/).
Historic source: [op_spam_v1.4.zip](https://myleott.com/op_spam_v1.4.zip).

These files and the study's adaptations to this corpus are provided under
**CC BY-NC-SA 3.0**, with the original [LICENSE](LICENSE) retained. They are
noncommercial and share-alike; the repository software license does not replace
these terms. The authors do not endorse this adaptation.

Changes: text files were converted to CSV with binary labels and polarity,
shuffled into the study's saved 80/10/10 splits, and cleaned with
`mixed_dedup_v1`; four duplicate records were removed and provenance fields were
added. The resulting 1,596 records keep the saved order and retained text.
These are study-specific splits, not official fold or hotel-disjoint evaluation.
