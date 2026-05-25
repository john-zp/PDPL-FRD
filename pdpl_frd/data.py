import json
import os
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

TEXT_COL_CANDIDATES = ["review_text", "text", "review", "content", "sentence"]
LABEL_COL_CANDIDATES = ["label", "is_fake", "fake", "target", "deceptive", "spam"]


def _read_table(path: str) -> pd.DataFrame:
    if path.endswith(".csv"):
        return pd.read_csv(path)
    if path.endswith(".jsonl") or path.endswith(".json"):
        return pd.read_json(path, lines=True)
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported data file: {path}")


def find_split_file(data_dir: str, split: str) -> Optional[str]:
    for ext in ["csv", "jsonl", "json", "parquet"]:
        p = os.path.join(data_dir, f"{split}.{ext}")
        if os.path.exists(p):
            return p
    return None


def infer_columns(df: pd.DataFrame, text_col: Optional[str], label_col: Optional[str]) -> Tuple[str, str]:
    if text_col is None:
        for c in TEXT_COL_CANDIDATES:
            if c in df.columns:
                text_col = c
                break
    if label_col is None:
        for c in LABEL_COL_CANDIDATES:
            if c in df.columns:
                label_col = c
                break
    if text_col is None or text_col not in df.columns:
        raise ValueError(f"Text column not found. Available columns: {list(df.columns)}")
    if label_col is None or label_col not in df.columns:
        raise ValueError(f"Label column not found. Available columns: {list(df.columns)}")
    return text_col, label_col


def normalize_labels(series: pd.Series) -> np.ndarray:
    values = series.values
    if series.dtype == object:
        mapping = {
            "real": 0,
            "genuine": 0,
            "credible": 0,
            "truthful": 0,
            "non-deceptive": 0,
            "non_deceptive": 0,
            "non-spam": 0,
            "non_spam": 0,
            "human": 0,
            "true": 0,
            "0": 0,
            "fake": 1,
            "deceptive": 1,
            "spam": 1,
            "generated": 1,
            "llm": 1,
            "ai": 1,
            "machine": 1,
            "uncredible": 1,
            "false": 1,
            "1": 1,
        }
        out = []
        for v in values:
            key = str(v).strip().lower()
            if key not in mapping:
                raise ValueError(f"Unknown label value {v!r}; use 0/1 or real/fake.")
            out.append(mapping[key])
        return np.asarray(out, dtype=np.int64)
    return series.astype(int).values.astype(np.int64)


def select_known_fake_indices(labels: np.ndarray, known_fake_ratio: float, seed: int, min_one: bool = True) -> np.ndarray:
    labels = np.asarray(labels).astype(int)
    fake_idx = np.where(labels == 1)[0]
    rng = np.random.RandomState(seed)
    fake_idx = fake_idx.copy()
    rng.shuffle(fake_idx)
    if len(fake_idx) == 0:
        return np.asarray([], dtype=np.int64)
    ratio = float(known_fake_ratio)
    keep_n = int(round(len(fake_idx) * ratio))
    if min_one and ratio > 0:
        keep_n = max(1, keep_n)
    keep_n = min(len(fake_idx), max(0, keep_n))
    return np.sort(fake_idx[:keep_n].astype(np.int64))


def save_known_fake_split(path: str, labels: np.ndarray, known_fake_indices: np.ndarray, known_fake_ratio: float, seed: int) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    labels = np.asarray(labels).astype(int)
    fake_idx = np.where(labels == 1)[0]
    payload = {
        "known_fake_ratio": float(known_fake_ratio),
        "seed": int(seed),
        "num_train_samples": int(len(labels)),
        "num_fake_total": int(len(fake_idx)),
        "num_known_fake": int(len(known_fake_indices)),
        "known_fake_indices": [int(i) for i in known_fake_indices],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def build_review_signal_features(texts: Iterable[str]) -> np.ndarray:
    """Lightweight review-quality signals used as local stand-ins for LLM-enhanced cues."""
    rows = []
    absolute_terms = {"perfect", "best", "worst", "amazing", "miracle", "everyone", "always", "never", "guaranteed"}
    hedge_terms = {"maybe", "almost", "slightly", "somewhat", "probably", "decent", "expected"}
    for text in texts:
        s = str(text)
        toks = simple_tokenize(s)
        n_tok = max(1, len(toks))
        n_chars = max(1, len(s))
        lower_toks = [t.lower() for t in toks]
        rows.append(
            [
                min(n_tok / 256.0, 1.0),
                sum(1 for c in s if c == "!") / n_chars,
                sum(1 for c in s if c == "?") / n_chars,
                sum(1 for c in s if c.isupper()) / n_chars,
                len(set(lower_toks)) / n_tok,
                sum(1 for t in lower_toks if t in absolute_terms) / n_tok,
                sum(1 for t in lower_toks if t in hedge_terms) / n_tok,
                float(any("received" in t for t in lower_toks)),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def _limit_df(df: pd.DataFrame, label_col: str, max_samples: Optional[int], seed: int) -> pd.DataFrame:
    if max_samples is None or max_samples <= 0 or len(df) <= max_samples:
        return df.reset_index(drop=True)
    labels = normalize_labels(df[label_col])
    rng = np.random.RandomState(seed)
    selected = []
    for label in [0, 1]:
        idx = np.where(labels == label)[0]
        if len(idx) == 0:
            continue
        take = max(1, int(round(max_samples * len(idx) / len(df))))
        take = min(len(idx), take)
        selected.extend(rng.choice(idx, size=take, replace=False).tolist())
    if len(selected) < max_samples:
        remaining = np.setdiff1d(np.arange(len(df)), np.asarray(selected, dtype=int), assume_unique=False)
        if len(remaining) > 0:
            extra = rng.choice(remaining, size=min(len(remaining), max_samples - len(selected)), replace=False)
            selected.extend(extra.tolist())
    rng.shuffle(selected)
    return df.iloc[selected[:max_samples]].reset_index(drop=True)


def simple_tokenize(text: str) -> List[str]:
    text = str(text).lower()
    return re.findall(r"[\w']+|[^\w\s]", text, flags=re.UNICODE)


class SimpleVocab:
    def __init__(self, min_freq: int = 1, max_size: int = 50000):
        self.min_freq = min_freq
        self.max_size = max_size
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.stoi = {self.pad_token: 0, self.unk_token: 1}
        self.itos = [self.pad_token, self.unk_token]

    def fit(self, texts: Iterable[str]) -> None:
        counter = Counter()
        for text in texts:
            counter.update(simple_tokenize(text))
        for tok, freq in counter.most_common(self.max_size - len(self.itos)):
            if freq < self.min_freq:
                continue
            if tok not in self.stoi:
                self.stoi[tok] = len(self.itos)
                self.itos.append(tok)

    def encode(self, text: str, max_length: int) -> Tuple[List[int], List[int]]:
        ids = [self.stoi.get(tok, 1) for tok in simple_tokenize(text)[:max_length]]
        mask = [1] * len(ids)
        if len(ids) < max_length:
            pad = max_length - len(ids)
            ids += [0] * pad
            mask += [0] * pad
        return ids, mask

    def to_dict(self) -> Dict:
        return {"min_freq": self.min_freq, "max_size": self.max_size, "itos": self.itos}

    @classmethod
    def from_dict(cls, d: Dict) -> "SimpleVocab":
        obj = cls(d.get("min_freq", 1), d.get("max_size", 50000))
        obj.itos = list(d["itos"])
        obj.stoi = {tok: i for i, tok in enumerate(obj.itos)}
        return obj


class FakeReviewDataset:
    """In-memory dataset with optional limited fake-label simulation."""

    def __init__(
        self,
        df: pd.DataFrame,
        text_col: str,
        label_col: str,
        encoder_type: str,
        max_length: int,
        tokenizer=None,
        vocab: Optional[SimpleVocab] = None,
        known_fake_ratio: float = 1.0,
        split: str = "train",
        seed: int = 0,
        use_llm_features: bool = True,
        known_fake_indices_path: Optional[str] = None,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.text_col = text_col
        self.label_col = label_col
        self.encoder_type = encoder_type
        self.max_length = max_length
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.split = split
        self.use_llm_features = bool(use_llm_features)
        self.texts = self.df[text_col].fillna("").astype(str).tolist()
        self.labels = normalize_labels(self.df[label_col])  # 0 real, 1 fake
        self.supervised_labels = self.labels.copy()
        self.known_fake_indices_selected = np.where(self.labels == 1)[0].astype(np.int64)

        # Simulate limited fake labels only for training: mask a portion of fake samples as unlabeled (-1).
        if split == "train":
            known_fake_idx = select_known_fake_indices(self.labels, known_fake_ratio, seed)
            self.known_fake_indices_selected = known_fake_idx
            known_fake = set(known_fake_idx.tolist())
            fake_idx = np.where(self.labels == 1)[0]
            for idx in fake_idx:
                if idx not in known_fake:
                    self.supervised_labels[idx] = -1
            if known_fake_indices_path:
                save_known_fake_split(known_fake_indices_path, self.labels, known_fake_idx, known_fake_ratio, seed)

        self.group_keys = self._build_group_keys()
        self.signal_features = torch.tensor(build_review_signal_features(self.texts), dtype=torch.float32)
        self.encodings = self._encode_all()

    def _build_group_keys(self) -> List[Tuple]:
        keys = []
        has_product = "product_id" in self.df.columns
        has_rating = "rating" in self.df.columns
        for _, row in self.df.iterrows():
            if has_product and has_rating:
                keys.append((row["product_id"], row["rating"]))
            elif has_product:
                keys.append((row["product_id"],))
            else:
                keys.append(("all",))
        return keys

    def _encode_all(self) -> Dict[str, torch.Tensor]:
        if self.encoder_type == "transformer":
            encoded = self.tokenizer(
                self.texts,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            return {k: v.long() for k, v in encoded.items() if k in {"input_ids", "attention_mask", "token_type_ids"}}
        if self.encoder_type == "simple":
            input_ids, attention_mask = [], []
            for text in self.texts:
                ids, mask = self.vocab.encode(text, self.max_length)
                input_ids.append(ids)
                attention_mask.append(mask)
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }
        raise ValueError(f"Unknown encoder_type={self.encoder_type}")

    def __len__(self) -> int:
        return len(self.labels)

    def get_batch(self, indices: np.ndarray) -> Dict[str, torch.Tensor]:
        idx = torch.as_tensor(indices, dtype=torch.long)
        batch = {k: v[idx] for k, v in self.encodings.items()}
        batch["llm_features"] = self.signal_features[idx]
        batch["labels"] = torch.tensor(self.labels[indices], dtype=torch.float32)
        batch["supervised_labels"] = torch.tensor(self.supervised_labels[indices], dtype=torch.float32)
        batch["indices"] = torch.tensor(indices, dtype=torch.long)
        return batch

    def supervised_indices(self) -> np.ndarray:
        return np.where(self.supervised_labels >= 0)[0]

    def known_real_indices(self) -> np.ndarray:
        return np.where(self.supervised_labels == 0)[0]

    def known_fake_indices(self) -> np.ndarray:
        return np.where(self.supervised_labels == 1)[0]

    def unlabeled_indices(self) -> np.ndarray:
        return np.where(self.supervised_labels < 0)[0]


def load_datasets(
    data_dir: str,
    encoder_type: str,
    max_length: int,
    model_name: str = "roberta-base",
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    known_fake_ratio: float = 1.0,
    seed: int = 0,
    min_freq: int = 1,
    vocab_size: int = 50000,
    max_train_samples: Optional[int] = None,
    max_valid_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
    use_llm_features: bool = True,
    known_fake_indices_path: Optional[str] = None,
):
    train_path = find_split_file(data_dir, "train")
    valid_path = find_split_file(data_dir, "valid") or find_split_file(data_dir, "val")
    test_path = find_split_file(data_dir, "test")
    if train_path is None:
        raise FileNotFoundError(f"No train file found under {data_dir}")
    train_df = _read_table(train_path)
    text_col, label_col = infer_columns(train_df, text_col, label_col)
    train_df = _limit_df(train_df, label_col, max_train_samples, seed)

    tokenizer = None
    vocab = None
    if encoder_type == "transformer":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    elif encoder_type == "simple":
        vocab = SimpleVocab(min_freq=min_freq, max_size=vocab_size)
        vocab.fit(train_df[text_col].fillna("").astype(str).tolist())
    else:
        raise ValueError("encoder_type must be 'simple' or 'transformer'.")

    train = FakeReviewDataset(
        train_df,
        text_col,
        label_col,
        encoder_type,
        max_length,
        tokenizer=tokenizer,
        vocab=vocab,
        known_fake_ratio=known_fake_ratio,
        split="train",
        seed=seed,
        use_llm_features=use_llm_features,
        known_fake_indices_path=known_fake_indices_path,
    )

    valid = None
    if valid_path:
        valid_df = _read_table(valid_path)
        valid_df = _limit_df(valid_df, label_col, max_valid_samples, seed)
        valid = FakeReviewDataset(valid_df, text_col, label_col, encoder_type, max_length, tokenizer, vocab, 1.0, "valid", seed, use_llm_features)

    test = None
    if test_path:
        test_df = _read_table(test_path)
        test_df = _limit_df(test_df, label_col, max_test_samples, seed)
        test = FakeReviewDataset(test_df, text_col, label_col, encoder_type, max_length, tokenizer, vocab, 1.0, "test", seed, use_llm_features)

    return train, valid, test, tokenizer, vocab, text_col, label_col
