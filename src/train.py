"""
train.py — HuggingFace Trainer loop for TQE sentence-level regression.

Usage:
  python src/train.py --config configs/ende_general.yaml
  python src/train.py --config configs/enes_edtech.yaml

Config YAML keys: see configs/*.yaml for annotated examples.
W&B logging is optional; set use_wandb: false in config to skip.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import yaml
from scipy.stats import pearsonr, spearmanr
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

from data import load_data
from model import META_FILE, TQEModel, load_tokenizer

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
        label=cfg.get("label", "raw"),
        split_by=cfg.get("split_by", "row"),
        data_tsv=cfg.get("data_tsv"),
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
        # A float below 1 is a fraction of all steps (transformers 5 folded warmup_ratio into this).
        warmup_steps=cfg.get("warmup_ratio", 0.1),
        weight_decay=cfg.get("weight_decay", 0.01),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="pearson_r",
        greater_is_better=True,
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
        data_collator=DataCollatorWithPadding(tokenizer),  # pads each batch to its longest pair
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    logger.info("Starting training: %s / %s", lang_pair, domain)
    trainer.train()

    # Save best checkpoint under a stable name for downstream scripts.
    best_dir = os.path.join(output_dir, "best_model")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    meta = {k: cfg.get(k, d) for k, d in (("lang_pair", None), ("domain", None), ("label", "raw"),
                                           ("split_by", "row"), ("seed", 42), ("max_seq_length", 256),
                                           ("data_tsv", None))}
    Path(best_dir, META_FILE).write_text(json.dumps(meta, indent=2))
    logger.info("Best model saved to %s", best_dir)
    _check_reload(trainer, best_dir, dataset["test"], cfg.get("max_seq_length", 256))

    # Final evaluation on test set (early stopping only watches validation; it would warn here).
    trainer.remove_callback(EarlyStoppingCallback)
    test_results = trainer.evaluate(eval_dataset=dataset["test"], metric_key_prefix="test")
    logger.info("Test set results: %s", test_results)
    for extra in (_register_check(trainer, tokenizer, cfg.get("max_seq_length", 256)),
                  _meaning_check(trainer, tokenizer, cfg, best_dir)):
        if extra:
            trainer.log(extra)  # the Helm records these beside the test metrics
            test_results.update(extra)

    results_path = Path(cfg.get("logging_dir", output_dir)) / "test_results.yaml"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        yaml.dump(test_results, f)
    logger.info("Test results written to %s", results_path)


def _register_check(trainer: Trainer, tokenizer, max_length: int) -> dict:
    """The project's question, asked of every run: on the accepted register-test triples, how often
    does the model score the natural English above the unnatural one? (register_eval.py gives the
    full tables; this is the headline, so runs can be compared in the Helm.)"""
    from evaluation import _batch_predict
    from register_eval import CONTROL, TRIPLES, score_triples

    if not Path(TRIPLES).exists():
        return {}
    df = pd.read_csv(TRIPLES, sep="\t", keep_default_na=False)
    df = df[df["status"] == "accepted"]
    model, device = trainer.model, trainer.args.device
    scored = score_triples(df, lambda s, m: _batch_predict(model, tokenizer, s, m, max_length, 32, device))
    natural = scored[scored["category"] != CONTROL]
    not_longer = natural[natural["unnatural_en"].str.len() <= natural["natural_en"].str.len()]
    # test_ prefix: the Helm's run view shows test_ metrics as result tiles
    out = {"test_register_naturalness_accuracy": float(natural["passed"].mean()),
           "test_register_not_longer_accuracy": float(not_longer["passed"].mean()),
           "test_register_category_accuracy": float(scored[scored["category"] == "register"]["passed"].mean()),
           "test_register_false_friend_control": float(scored[scored["category"] == CONTROL]["passed"].mean())}
    logger.info("Register test (%d accepted triples): %s", len(scored), out)
    return out


def _meaning_check(trainer: Trainer, tokenizer, cfg: dict, best_dir: str) -> dict:
    """Does the model turn down translations that mean something else? (meaning_eval.py explains the
    numbers.) Only for data with meaning errors in it. The pass mark is saved with the model, because
    an app that uses the model needs it."""
    from evaluation import _batch_predict
    from meaning_eval import meaning_check, read_tsv

    if cfg["domain"] != "comet" or "score" not in read_tsv(cfg["data_tsv"], nrows=1):
        return {}
    model, device, length = trainer.model, trainer.args.device, cfg.get("max_seq_length", 256)
    out, pairs = meaning_check(lambda s, m: _batch_predict(model, tokenizer, s, m, length, 32, device),
                               cfg["data_tsv"], cfg["lang_pair"])
    meta_path = Path(best_dir, META_FILE)
    meta_path.write_text(json.dumps({**json.loads(meta_path.read_text()), "pass_mark": round(out["pass_mark"], 4)}, indent=2))
    pairs.to_csv(Path(cfg["output_dir"], "meaning_pairs.tsv"), sep="\t", index=False)
    logger.info("Meaning check: %s", out)
    return {f"test_{k}": v for k, v in out.items()}


def _check_reload(trainer: Trainer, best_dir: str, test_set, max_length: int) -> None:
    """Reload the saved model and tokenizer the way evaluation.py does and make sure they predict what
    the in-memory model predicts. A silent save/load problem otherwise only shows up later as a
    model that seems to have learned nothing."""
    from evaluation import _batch_predict

    sample = test_set.select(range(min(64, len(test_set))))
    expected = trainer.predict(sample).predictions.reshape(-1)
    model = TQEModel.from_pretrained(best_dir).to(trainer.args.device)
    got = _batch_predict(model, load_tokenizer(best_dir), list(sample["src"]), list(sample["mt"]),
                         max_length, 32, trainer.args.device)
    gap = float(np.max(np.abs(expected - got)))
    if gap > 0.02:  # fp16 vs fp32 inference differ slightly; a broken reload differs a lot
        raise RuntimeError(f"Reloaded model disagrees with the trained one (max difference {gap:.3f})")
    logger.info("Reload check passed (max difference %.4f on %d test pairs)", gap, len(sample))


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
