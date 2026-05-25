from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pdpl_frd.data import SimpleVocab
from pdpl_frd.metrics import compute_metrics_from_scores
from pdpl_frd.utils import set_seed


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, channels: int = 128, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, channels, k) for k in (3, 4, 5)])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * len(self.convs), 1)

    def forward(self, input_ids, attention_mask=None):
        x = self.embedding(input_ids).transpose(1, 2)
        pooled = [torch.relu(conv(x)).max(dim=-1).values for conv in self.convs]
        return self.classifier(self.dropout(torch.cat(pooled, dim=-1))).squeeze(-1)


class BiLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, 1)

    def forward(self, input_ids, attention_mask):
        emb = self.embedding(input_ids)
        out, _ = self.lstm(emb)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(self.dropout(pooled)).squeeze(-1)


def _encode(texts, vocab: SimpleVocab, max_length: int):
    ids, masks = [], []
    for text in texts:
        input_ids, attention_mask = vocab.encode(text, max_length)
        ids.append(input_ids)
        masks.append(attention_mask)
    return torch.tensor(ids, dtype=torch.long), torch.tensor(masks, dtype=torch.long)


@torch.no_grad()
def _predict(model, loader, device):
    model.eval()
    scores = []
    labels = []
    for input_ids, masks, y in loader:
        logits = model(input_ids.to(device), masks.to(device))
        scores.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(scores), np.concatenate(labels)


def run_neural_baseline(
    train_texts,
    train_labels,
    test_texts,
    test_labels,
    method: str,
    seed: int = 42,
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 1e-3,
    max_length: int = 256,
    vocab_size: int = 50000,
    device: str = None,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    set_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    vocab = SimpleVocab(max_size=vocab_size)
    vocab.fit(train_texts)
    train_ids, train_masks = _encode(train_texts, vocab, max_length)
    test_ids, test_masks = _encode(test_texts, vocab, max_length)
    train_y = torch.tensor(np.asarray(train_labels), dtype=torch.float32)
    test_y = torch.tensor(np.asarray(test_labels), dtype=torch.float32)
    train_loader = DataLoader(TensorDataset(train_ids, train_masks, train_y), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(test_ids, test_masks, test_y), batch_size=batch_size)

    if method.lower() == "textcnn":
        model = TextCNN(len(vocab.itos)).to(device)
    elif method.lower() == "bilstm":
        model = BiLSTM(len(vocab.itos)).to(device)
    else:
        raise ValueError(f"Unknown neural baseline: {method}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(max(1, int(epochs))):
        model.train()
        for input_ids, masks, y in train_loader:
            logits = model(input_ids.to(device), masks.to(device))
            loss = loss_fn(logits, y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    y_score, y_true = _predict(model, test_loader, device)
    y_pred = (y_score >= 0.5).astype(int)
    return compute_metrics_from_scores(y_true, y_score, y_pred), y_score, y_pred
