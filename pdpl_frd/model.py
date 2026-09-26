from typing import Dict, Optional

import torch
from torch import nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class SimpleTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.output_dim = hidden_dim

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs) -> torch.Tensor:
        emb = self.embedding(input_ids)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.norm(self.dropout(pooled))


class TransformerTextEncoder(nn.Module):
    def __init__(self, model_name: str, freeze_encoder: bool = False, model_revision: Optional[str] = None, local_files_only: bool = False):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(model_name, revision=model_revision, local_files_only=local_files_only)
        self.output_dim = int(self.backbone.config.hidden_size)
        if freeze_encoder:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:
        args = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            args["token_type_ids"] = token_type_ids
        out = self.backbone(**args)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        # Robust CLS fallback.
        return out.last_hidden_state[:, 0]


class PDPLFakeReviewModel(nn.Module):
    """
    Progressive Disentangled Preference Learning model.

    Output logit convention:
      positive logit => fake review probability is high.
      credibility score for preference learning is -fake_logit.
    """

    def __init__(self, *args, **kwargs):
        raise RuntimeError("Use canonical_runtime.CanonicalModel; historical direct construction is disabled.")

    def encode_base(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        base_h = self.encoder(**{k: v for k, v in batch.items() if k in {"input_ids", "attention_mask", "token_type_ids"}})
        if self.signal_projection is not None and "llm_features" in batch:
            signal_h = self.signal_projection(batch["llm_features"].float())
            base_h = torch.cat([base_h, signal_h], dim=-1)
        return base_h

    def disentangle(self, base_h: torch.Tensor):
        semantic_h = self.semantic_learner(base_h)
        fake_h = self.fake_learner(base_h) if self.use_disentanglement else semantic_h
        semantic_h = F.normalize(semantic_h, p=2, dim=-1)
        fake_h = F.normalize(fake_h, p=2, dim=-1)
        return semantic_h, fake_h

    def apply_projection(self, semantic_h: torch.Tensor, projector: Optional[torch.Tensor], residual: float = 0.5) -> torch.Tensor:
        if projector is None:
            return semantic_h
        projected = semantic_h @ projector.to(device=semantic_h.device, dtype=semantic_h.dtype)
        return residual * semantic_h + (1.0 - residual) * projected

    def forward(self, batch: Dict[str, torch.Tensor], projector: Optional[torch.Tensor] = None, projection_residual: float = 0.5):
        base_h = self.encode_base(batch)
        semantic_h, fake_h = self.disentangle(base_h)
        clean_h = self.apply_projection(semantic_h, projector, projection_residual)
        fake_logit = self.classifier(clean_h).squeeze(-1)
        credibility_score = -fake_logit
        return {
            "fake_logit": fake_logit,
            "credibility_score": credibility_score,
            "base_h": base_h,
            "semantic_h": semantic_h,
            "fake_h": fake_h,
            "clean_h": clean_h,
        }

