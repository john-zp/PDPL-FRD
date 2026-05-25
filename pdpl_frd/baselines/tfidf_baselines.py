from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from pdpl_frd.metrics import compute_metrics_from_scores


def _classifier(method: str, seed: int):
    method = method.lower()
    if method == "tfidf_lr":
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    if method == "tfidf_svm":
        return LinearSVC(class_weight="balanced", random_state=seed)
    if method == "tfidf_rf":
        return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1)
    if method == "tfidf_xgb":
        try:
            from xgboost import XGBClassifier
        except Exception as exc:
            raise ImportError("XGBoost is not installed; skipping TF-IDF + XGBoost.") from exc
        return XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=seed,
        )
    if method == "tfidf_lgbm":
        try:
            from lightgbm import LGBMClassifier
        except Exception as exc:
            raise ImportError("LightGBM is not installed; skipping TF-IDF + LightGBM.") from exc
        return LGBMClassifier(n_estimators=200, class_weight="balanced", random_state=seed)
    raise ValueError(f"Unknown TF-IDF baseline: {method}")


def _scores(model: Pipeline, texts) -> np.ndarray:
    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return model.predict_proba(texts)[:, 1]
    raw = model.decision_function(texts)
    raw = np.clip(raw.astype(float), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-raw))


def run_tfidf_baseline(
    train_texts,
    train_labels,
    test_texts,
    test_labels,
    method: str,
    seed: int = 42,
    max_features: int = 50000,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=1)),
            ("clf", _classifier(method, seed)),
        ]
    )
    model.fit(train_texts, train_labels)
    y_score = _scores(model, test_texts)
    y_pred = (y_score >= 0.5).astype(int)
    return compute_metrics_from_scores(test_labels, y_score, y_pred), y_score, y_pred
