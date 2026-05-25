from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from pdpl_frd.metrics import compute_metrics_from_scores
from pdpl_frd.utils import set_seed


def run_plm_baseline(
    train_texts,
    train_labels,
    test_texts,
    test_labels,
    model_name: str,
    seed: int = 42,
    epochs: int = 2,
    batch_size: int = 8,
    lr: float = 2e-5,
    max_length: int = 256,
    device: str = None,
    local_files_only: bool = False,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except Exception as exc:
        raise RuntimeError("transformers is not installed; PLM baselines require transformers.") from exc

    set_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, local_files_only=local_files_only)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {model_name}. Download it first or run with a populated Hugging Face cache."
        ) from exc

    enc_train = tokenizer(list(train_texts), truncation=True, padding="max_length", max_length=max_length, return_tensors="pt")
    enc_test = tokenizer(list(test_texts), truncation=True, padding="max_length", max_length=max_length, return_tensors="pt")
    train_y = torch.tensor(np.asarray(train_labels), dtype=torch.long)
    test_y = torch.tensor(np.asarray(test_labels), dtype=torch.long)
    train_loader = DataLoader(
        TensorDataset(enc_train["input_ids"], enc_train["attention_mask"], train_y),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(enc_test["input_ids"], enc_test["attention_mask"], test_y),
        batch_size=batch_size,
    )

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(max(1, int(epochs))):
        model.train()
        for input_ids, mask, y in train_loader:
            out = model(input_ids=input_ids.to(device), attention_mask=mask.to(device), labels=y.to(device))
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            opt.step()

    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for input_ids, mask, y in test_loader:
            logits = model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits
            scores.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
            labels.append(y.numpy())
    y_score = np.concatenate(scores)
    y_true = np.concatenate(labels)
    y_pred = (y_score >= 0.5).astype(int)
    return compute_metrics_from_scores(y_true, y_score, y_pred), y_score, y_pred
