import argparse
import json
import os

import pandas as pd
import torch

from pdpl_frd.data import FakeReviewDataset, SimpleVocab, _read_table, infer_columns
from pdpl_frd.metrics import compute_binary_metrics
from pdpl_frd.model import PDPLFakeReviewModel
from pdpl_frd.utils import move_batch_to_device, save_json


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a PDPL-FRD checkpoint.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data_file", type=str, required=True)
    p.add_argument("--output_json", type=str, default=None)
    p.add_argument("--predictions_csv", type=str, default=None)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    extra = ckpt.get("extra", {})
    model_args = extra["model_args"]
    vocab = SimpleVocab.from_dict(extra["vocab"]) if extra.get("vocab") else None

    tokenizer = None
    if model_args["encoder_type"] == "transformer":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(extra.get("model_name", model_args.get("model_name", "roberta-base")), use_fast=True)

    df = _read_table(args.data_file)
    text_col, label_col = infer_columns(df, extra.get("text_col"), extra.get("label_col"))
    dataset = FakeReviewDataset(
        df,
        text_col=text_col,
        label_col=label_col,
        encoder_type=model_args["encoder_type"],
        max_length=int(extra.get("max_length", 256)),
        tokenizer=tokenizer,
        vocab=vocab,
        known_fake_ratio=1.0,
        split="test",
    )

    model = PDPLFakeReviewModel(**model_args)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    projector = ckpt.get("projector")

    logits, labels = [], []
    for start in range(0, len(dataset), args.batch_size):
        idx = torch.arange(start, min(start + args.batch_size, len(dataset))).numpy()
        batch = move_batch_to_device(dataset.get_batch(idx), device)
        out = model(batch, projector=projector)
        logits.append(out["fake_logit"].detach().cpu())
        labels.append(batch["labels"].detach().cpu())
    logits = torch.cat(logits).numpy()
    labels = torch.cat(labels).numpy()
    metrics = compute_binary_metrics(labels, logits)
    probs = 1.0 / (1.0 + torch.exp(-torch.tensor(logits))).numpy()
    preds = (probs >= 0.5).astype(int)
    print(json.dumps(metrics, indent=2))
    if args.output_json:
        save_json(metrics, args.output_json)
    if args.predictions_csv:
        os.makedirs(os.path.dirname(args.predictions_csv) or ".", exist_ok=True)
        pd.DataFrame({"y_true": labels.astype(int), "y_score": probs, "y_pred": preds}).to_csv(args.predictions_csv, index=False)


if __name__ == "__main__":
    main()
