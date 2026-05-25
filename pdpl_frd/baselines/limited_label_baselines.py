from typing import Dict, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from pdpl_frd.metrics import compute_metrics_from_scores


def _fit_lr(texts, labels, seed: int):
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
        ]
    )
    model.fit(texts, labels)
    return model


def _score(model, texts):
    return model.predict_proba(texts)[:, 1]


def run_limited_label_baseline(
    train_texts,
    train_labels,
    known_fake_indices,
    test_texts,
    test_labels,
    method: str,
    seed: int = 42,
    pseudo_threshold: float = 0.8,
    self_training_rounds: int = 3,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    train_labels = np.asarray(train_labels).astype(int)
    known_fake = set(int(i) for i in known_fake_indices)
    known_mask = np.asarray([(label == 0) or (i in known_fake) for i, label in enumerate(train_labels)], dtype=bool)
    unlabeled_idx = np.asarray([i for i, label in enumerate(train_labels) if label == 1 and i not in known_fake], dtype=int)

    texts = np.asarray(list(train_texts), dtype=object)
    labels = train_labels.copy()
    method = method.lower()

    if method == "limited_supervised":
        model = _fit_lr(texts[known_mask].tolist(), labels[known_mask], seed)
    elif method == "pseudo_labeling":
        model = _fit_lr(texts[known_mask].tolist(), labels[known_mask], seed)
        if len(unlabeled_idx) > 0:
            scores = _score(model, texts[unlabeled_idx].tolist())
            add_idx = unlabeled_idx[scores >= pseudo_threshold]
            if len(add_idx) > 0:
                add_mask = known_mask.copy()
                add_mask[add_idx] = True
                labels[add_idx] = 1
                model = _fit_lr(texts[add_mask].tolist(), labels[add_mask], seed)
    elif method == "self_training":
        add_mask = known_mask.copy()
        model = _fit_lr(texts[add_mask].tolist(), labels[add_mask], seed)
        remaining = set(int(i) for i in unlabeled_idx)
        for _ in range(max(1, int(self_training_rounds))):
            if not remaining:
                break
            idx = np.asarray(sorted(remaining), dtype=int)
            scores = _score(model, texts[idx].tolist())
            confident = idx[(scores >= pseudo_threshold) | (scores <= 1.0 - pseudo_threshold)]
            if len(confident) == 0:
                break
            labels[confident] = (scores[(scores >= pseudo_threshold) | (scores <= 1.0 - pseudo_threshold)] >= 0.5).astype(int)
            add_mask[confident] = True
            remaining -= set(int(i) for i in confident)
            model = _fit_lr(texts[add_mask].tolist(), labels[add_mask], seed)
    else:
        raise ValueError(f"Unknown limited-label baseline: {method}")

    y_score = _score(model, test_texts)
    y_pred = (y_score >= 0.5).astype(int)
    return compute_metrics_from_scores(test_labels, y_score, y_pred), y_score, y_pred
