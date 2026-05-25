import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from pdpl_frd.data import load_datasets
from pdpl_frd.metrics import RESULT_METRIC_COLUMNS, compute_binary_metrics, metrics_for_result_row
from pdpl_frd.model import PDPLFakeReviewModel
from pdpl_frd.trainer import PDPLTrainer, TrainConfig
from pdpl_frd.utils import append_csv_row, ensure_dir, save_json, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Train PDPL-FRD for fake review detection under limited labels.")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="outputs/pdpl_frd")
    p.add_argument("--dataset_name", type=str, default=None)
    p.add_argument("--method_name", type=str, default="LLM-PDPL")
    p.add_argument("--variant", type=str, default="full")
    p.add_argument("--result_file", type=str, default="results/main_results.csv")
    p.add_argument("--limited_curve_file", type=str, default="results/limited_label_curve.csv")
    p.add_argument("--predictions_file", type=str, default=None)
    p.add_argument("--split_dir", type=str, default="experiments/splits")
    p.add_argument("--text_col", type=str, default=None)
    p.add_argument("--label_col", type=str, default=None)
    p.add_argument("--encoder_type", type=str, choices=["simple", "transformer"], default="simple")
    p.add_argument("--model_name", type=str, default="roberta-base")
    p.add_argument("--freeze_encoder", action="store_true")
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--vocab_size", type=int, default=50000)
    p.add_argument("--min_freq", type=int, default=1)
    p.add_argument("--known_fake_ratio", type=float, default=0.2)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_valid_samples", type=int, default=None)
    p.add_argument("--max_test_samples", type=int, default=None)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps_per_epoch", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--lambda_ce", type=float, default=1.0)
    p.add_argument("--lambda_pref", type=float, default=1.0)
    p.add_argument("--lambda_dis", type=float, default=0.05)
    p.add_argument("--use_projection", action="store_true", default=None)
    p.add_argument("--use_llm_features", action="store_true", default=None)
    p.add_argument("--no_llm_features", action="store_true")
    p.add_argument("--no_disentanglement", action="store_true")
    p.add_argument("--no_projection", action="store_true")
    p.add_argument("--no_progressive_mining", action="store_true")
    p.add_argument("--use_reward_calibration", action="store_true", default=None)
    p.add_argument("--no_reward_calibration", action="store_true")
    p.add_argument("--no_preference_loss", action="store_true")
    p.add_argument("--projector_threshold", type=float, default=3.0)
    p.add_argument("--projector_max_features", type=int, default=4096)
    p.add_argument("--projection_residual", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.3)
    p.add_argument("--mining_warmup_epochs", type=int, default=1)
    p.add_argument("--mining_epochs_to_max", type=int, default=5)
    p.add_argument("--rc_ema_beta", type=float, default=0.98)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--early_stop_patience", type=int, default=5)
    p.add_argument("--metric_for_best", type=str, default="macro_f1")
    p.add_argument("--no_save_checkpoint", action="store_true", help="Do not write large best.pt checkpoints; metrics and predictions are still saved.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def _resolve_feature_flags(args):
    args.use_llm_features = (True if args.use_llm_features is None else bool(args.use_llm_features)) and not args.no_llm_features
    args.use_disentanglement = not args.no_disentanglement
    if args.use_projection is None:
        args.use_projection = not args.no_projection
    else:
        args.use_projection = bool(args.use_projection) and not args.no_projection
    args.use_progressive_mining = not args.no_progressive_mining
    if args.use_reward_calibration is None:
        args.use_reward_calibration = not args.no_reward_calibration
    else:
        args.use_reward_calibration = bool(args.use_reward_calibration) and not args.no_reward_calibration
    args.use_preference_loss = not args.no_preference_loss
    if not args.use_preference_loss:
        args.lambda_pref = 0.0
    if not args.use_disentanglement:
        args.lambda_dis = 0.0
    if not args.use_progressive_mining:
        args.gamma = 0.0
    return args


def _dataset_name_from_dir(data_dir: str) -> str:
    return os.path.basename(os.path.normpath(data_dir))


def _sigmoid(x):
    x = np.clip(np.asarray(x, dtype=float), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def main():
    args = _resolve_feature_flags(parse_args())
    set_seed(args.seed)
    ensure_dir(args.output_dir)
    dataset_name = args.dataset_name or _dataset_name_from_dir(args.data_dir)
    ratio_tag = f"{args.known_fake_ratio:.2f}"
    split_suffix = f"_max_train_{args.max_train_samples}" if args.max_train_samples is not None else ""
    split_path = os.path.join(args.split_dir, dataset_name, f"known_fake_ratio_{ratio_tag}_seed_{args.seed}{split_suffix}.json")
    save_json(vars(args), os.path.join(args.output_dir, "args.json"))

    train_ds, valid_ds, test_ds, tokenizer, vocab, text_col, label_col = load_datasets(
        data_dir=args.data_dir,
        encoder_type=args.encoder_type,
        max_length=args.max_length,
        model_name=args.model_name,
        text_col=args.text_col,
        label_col=args.label_col,
        known_fake_ratio=args.known_fake_ratio,
        seed=args.seed,
        min_freq=args.min_freq,
        vocab_size=args.vocab_size,
        max_train_samples=args.max_train_samples,
        max_valid_samples=args.max_valid_samples,
        max_test_samples=args.max_test_samples,
        use_llm_features=args.use_llm_features,
        known_fake_indices_path=split_path,
    )

    if valid_ds is None:
        print("No valid split found; test split will be used for monitoring if available.")
        valid_ds = test_ds

    model_args = {
        "encoder_type": args.encoder_type,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "vocab_size": len(vocab.itos) if vocab is not None else None,
        "model_name": args.model_name,
        "freeze_encoder": args.freeze_encoder,
        "use_llm_features": args.use_llm_features,
        "use_disentanglement": args.use_disentanglement,
        "signal_feature_dim": 8,
    }
    model = PDPLFakeReviewModel(**model_args)

    cfg = TrainConfig(
        output_dir=args.output_dir,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        beta=args.beta,
        lambda_ce=args.lambda_ce,
        lambda_pref=args.lambda_pref,
        lambda_dis=args.lambda_dis,
        use_llm_features=args.use_llm_features,
        use_disentanglement=args.use_disentanglement,
        use_projection=args.use_projection,
        use_progressive_mining=args.use_progressive_mining,
        use_reward_calibration=args.use_reward_calibration,
        use_preference_loss=args.use_preference_loss,
        projector_threshold=args.projector_threshold,
        projector_max_features=args.projector_max_features,
        projection_residual=args.projection_residual,
        gamma=args.gamma,
        mining_warmup_epochs=args.mining_warmup_epochs,
        mining_epochs_to_max=args.mining_epochs_to_max,
        rc_ema_beta=args.rc_ema_beta,
        max_grad_norm=args.max_grad_norm,
        early_stop_patience=args.early_stop_patience,
        metric_for_best=args.metric_for_best,
        save_checkpoints=not args.no_save_checkpoint,
    )

    trainer = PDPLTrainer(model, train_ds, valid_ds, cfg, torch.device(args.device))
    trainer.checkpoint_extra = {
        "model_args": model_args,
        "vocab": vocab.to_dict() if vocab is not None else None,
        "text_col": text_col,
        "label_col": label_col,
        "max_length": args.max_length,
        "encoder_type": args.encoder_type,
        "model_name": args.model_name,
    }
    result = trainer.fit()
    print(json.dumps(result, indent=2))

    if test_ds is not None:
        pred = trainer.predict_dataset(test_ds)
        metrics = compute_binary_metrics(pred["labels"], pred["logits"])
        save_json(metrics, os.path.join(args.output_dir, "test_metrics.json"))
        y_score = _sigmoid(pred["logits"])
        y_pred = (y_score >= 0.5).astype(int)
        predictions = pd.DataFrame({"y_true": pred["labels"].astype(int), "y_score": y_score, "y_pred": y_pred})
        pred_path = args.predictions_file or os.path.join(args.output_dir, "test_predictions.csv")
        ensure_dir(os.path.dirname(pred_path) or ".")
        predictions.to_csv(pred_path, index=False)
        row = {
            "dataset": dataset_name,
            "method": args.method_name,
            "variant": args.variant,
            "known_fake_ratio": args.known_fake_ratio,
            "seed": args.seed,
            **metrics_for_result_row(metrics),
        }
        if args.result_file:
            result_fields = ["dataset", "method", "known_fake_ratio", "seed", *RESULT_METRIC_COLUMNS]
            if "ablation" in os.path.basename(args.result_file).lower():
                result_fields = ["dataset", "variant", "known_fake_ratio", "seed", *RESULT_METRIC_COLUMNS]
            append_csv_row(row, args.result_file, result_fields)
        same_result_file = (
            args.result_file
            and args.limited_curve_file
            and os.path.abspath(args.result_file) == os.path.abspath(args.limited_curve_file)
        )
        if args.limited_curve_file and not same_result_file:
            append_csv_row(
                {
                    "dataset": dataset_name,
                    "method": args.method_name,
                    "known_fake_ratio": args.known_fake_ratio,
                    "seed": args.seed,
                    "macro_f1": metrics.get("macro_f1", float("nan")),
                    "fake_f1": metrics.get("fake_f1", float("nan")),
                    "pr_auc": metrics.get("pr_auc", float("nan")),
                    "top10_fake_capture": metrics.get("top10_fake_capture", float("nan")),
                    "real_preservation_rate": metrics.get("real_preservation_rate", float("nan")),
                },
                args.limited_curve_file,
                ["dataset", "method", "known_fake_ratio", "seed", "macro_f1", "fake_f1", "pr_auc", "top10_fake_capture", "real_preservation_rate"],
            )
        print("Test metrics:")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
