"""
train.py — HuggingFace Trainer loop for TQE sentence-level regression.

Usage:
  python src/train.py --config configs/ende_general.yaml
  python src/train.py --config configs/enes_edtech.yaml

Config YAML keys: see configs/*.yaml for annotated examples.
W&B logging is optional; set use_wandb: false in config to skip.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import yaml
from scipy.stats import pearsonr, spearmanr
from transformers import (
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

from data import load_data
from model import TQEModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(eval_pred) -> dict:
    """
    Called by Trainer after each evaluation step.

    Returns Pearson r, Spearman rho, and MAE.
    Trainer selects best checkpoint by the metric named in TrainingArguments.metric_for_best_model.
    """
    logits, labels = eval_pred
    preds = logits.squeeze(-1) if logits.ndim == 2 else logits
    pearson_r, _ = pearsonr(preds, labels)
    spearman_rho, _ = spearmanr(preds, labels)
    mae = float(np.mean(np.abs(preds - labels)))
    return {
        "pearson_r": float(pearson_r),
        "spearman_rho": float(spearman_rho),
        "mae": mae,
    }


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

def train(cfg: dict) -> None:
    lang_pair: str = cfg["lang_pair"]
    domain: str = cfg["domain"]
    model_name: str = cfg["model_name"]
    output_dir: str = cfg["output_dir"]
    use_wandb: bool = cfg.get("use_wandb", False)

    # W&B setup — gracefully disabled when credentials are absent or use_wandb=false.
    if use_wandb:
        try:
            import wandb
            wandb.init(
                project=cfg.get("wandb_project", "tqe"),
                config=cfg,
                name=f"{lang_pair}_{domain}",
            )
        except Exception as exc:
            logger.warning("W&B init failed (%s). Continuing without logging.", exc)
            use_wandb = False

    report_to = "wandb" if use_wandb else "none"

    # Data — tokenizer is also saved alongside the best checkpoint below.
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dataset = load_data(
        lang_pair=lang_pair,
        domain=domain,
        tokenizer_name=model_name,
        max_length=cfg.get("max_seq_length", 256),
        seed=cfg.get("seed", 42),
    )

    # Model — support warm-starting from a previous checkpoint (e.g. EN-DE → EN-ES transfer).
    pretrained_checkpoint = cfg.get("pretrained_checkpoint")
    if pretrained_checkpoint and Path(pretrained_checkpoint).exists():
        logger.info("Loading from checkpoint: %s", pretrained_checkpoint)
        model = TQEModel.from_pretrained(pretrained_checkpoint)
    else:
        if pretrained_checkpoint:
            logger.warning(
                "pretrained_checkpoint '%s' not found; initializing from %s.",
                pretrained_checkpoint, model_name,
            )
        model = TQEModel.from_xlmr_pretrained(model_name)

    # TrainingArguments
    # DESIGN NOTE: label_names must include "labels" so Trainer passes them to forward().
    # If adding word-level labels later, extend label_names and update compute_metrics.
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg["num_epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        warmup_ratio=cfg.get("warmup_ratio", 0.1),
        weight_decay=cfg.get("weight_decay", 0.01),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="pearson_r",
        greater_is_better=True,
        logging_dir=cfg.get("logging_dir", os.path.join(output_dir, "logs")),
        report_to=report_to,
        seed=cfg.get("seed", 42),
        # fp16 speeds up training on CUDA; disable on CPU or MPS.
        fp16=_cuda_available(),
        label_names=["labels"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    logger.info("Starting training: %s / %s", lang_pair, domain)
    trainer.train()

    # Save best checkpoint under a stable name for downstream scripts.
    best_dir = os.path.join(output_dir, "best_model")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    logger.info("Best model saved to %s", best_dir)

    # Final evaluation on test set.
    test_results = trainer.evaluate(eval_dataset=dataset["test"], metric_key_prefix="test")
    logger.info("Test set results: %s", test_results)

    results_path = Path(cfg.get("logging_dir", output_dir)) / "test_results.yaml"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        yaml.dump(test_results, f)
    logger.info("Test results written to %s", results_path)


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TQE sentence-level regression model.")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg)
