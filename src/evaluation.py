"""
evaluation.py — Offline evaluation of a trained TQE checkpoint.

Standard metrics:  Pearson r, Spearman rho, MAE vs. DA scores.
Register metric:   % of contrastive (fluent, disfluent) pairs ranked correctly.
                   This is the evaluation surface that standard QE benchmarks miss.

Usage:
  # Standard evaluation on a dataset split:
  python src/evaluation.py \\
      --checkpoint checkpoints/ende_general/best_model \\
      --lang_pair en-de --domain general --split test

  # With contrastive register evaluation:
  python src/evaluation.py \\
      --checkpoint checkpoints/enes_edtech/best_model \\
      --lang_pair en-es --domain edtech --split test \\
      --contrastive_set data/raw/enes_contrastive.tsv
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).parent))

from data import load_data
from model import TQEModel, load_meta, load_tokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _batch_predict(
    model: TQEModel,
    tokenizer,
    srcs: list[str],
    mts: list[str],
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    all_preds = []

    for i in range(0, len(srcs), batch_size):
        batch_srcs = srcs[i : i + batch_size]
        batch_mts = mts[i : i + batch_size]
        encoded = tokenizer(
            batch_srcs,
            batch_mts,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model(**encoded)
        # logits are already shape (batch,) — an extra squeeze would collapse a
        # final single-example batch to 0-d and break np.concatenate.
        preds = outputs["logits"].cpu().numpy()
        all_preds.append(preds)

    return np.concatenate(all_preds)


# ---------------------------------------------------------------------------
# Standard evaluation
# ---------------------------------------------------------------------------

def evaluate_standard(
    model: TQEModel,
    tokenizer,
    lang_pair: str,
    domain: str,
    split: str,
    max_length: int,
    batch_size: int,
    device: torch.device,
    label: str = "raw",
    split_by: str = "row",
    seed: int = 42,
) -> dict:
    """Run standard QE evaluation metrics on a dataset split. label/split_by/seed must match the
    checkpoint's training run (main() reads them from its tqe_meta.json) or the split differs."""
    logger.info("Loading dataset: %s / %s [%s] (label=%s, split_by=%s)", lang_pair, domain, split, label, split_by)
    dataset_dict = load_data(lang_pair=lang_pair, domain=domain, max_length=max_length,
                             label=label, split_by=split_by, seed=seed)
    split_data = dataset_dict[split]

    srcs = list(split_data["src"])
    mts = list(split_data["mt"])
    labels = np.array(split_data["labels"], dtype=np.float32)

    preds = _batch_predict(model, tokenizer, list(srcs), list(mts), max_length, batch_size, device)

    pearson_r, _ = pearsonr(preds, labels)
    spearman_rho, _ = spearmanr(preds, labels)
    mae = float(np.mean(np.abs(preds - labels)))

    results = {
        "split": split,
        "lang_pair": lang_pair,
        "domain": domain,
        "label": label,
        "split_by": split_by,
        "n": len(labels),
        "pearson_r": float(pearson_r),
        "spearman_rho": float(spearman_rho),
        "mae": mae,
    }
    return results


# ---------------------------------------------------------------------------
# Contrastive register evaluation
# ---------------------------------------------------------------------------

def evaluate_contrastive(
    model: TQEModel,
    tokenizer,
    tsv_path: str,
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> dict:
    """
    Contrastive register evaluation.

    TSV format: src \\t fluent_mt \\t disfluent_mt
    Metric: % of pairs where model score(fluent_mt) > model score(disfluent_mt).

    This captures naturalness/register appropriateness, which standard DA-score
    evaluation cannot measure — a disfluent but technically adequate translation
    will often receive near-identical DA scores from crowd annotators.

    TODO (contrastive set construction):
      - The tsv should contain pairs curated for register contrast, NOT adequacy contrast.
        Examples: formal vs. informal register, textbook phrasing vs. natural phrasing,
        word-for-word calques vs. idiomatic equivalents.
      - ~200–500 pairs is sufficient for a meaningful ranking accuracy signal.
      - Avoid pairs where the disfluent translation has actual translation errors —
        those are adequacy failures and DA scores will already catch them.
      - Consider stratifying by sentence length / complexity for sub-analysis.

    DESIGN NOTE for word-level QE:
      Once word-level OK/BAD labels are available, add a token-level contrastive metric:
      "what % of BAD tokens in disfluent_mt receive lower per-token scores than the
      corresponding OK tokens in fluent_mt?" This requires aligning token spans across
      the two MT hypotheses, which is non-trivial. Flag for later.
    """
    df = pd.read_csv(tsv_path, sep="\t", names=["src", "fluent_mt", "disfluent_mt"])
    logger.info("Loaded %d contrastive pairs from %s", len(df), tsv_path)

    fluent_scores = _batch_predict(
        model, tokenizer, df["src"].tolist(), df["fluent_mt"].tolist(),
        max_length, batch_size, device,
    )
    disfluent_scores = _batch_predict(
        model, tokenizer, df["src"].tolist(), df["disfluent_mt"].tolist(),
        max_length, batch_size, device,
    )

    correct = int(np.sum(fluent_scores > disfluent_scores))
    accuracy = correct / len(df)
    mean_margin = float(np.mean(fluent_scores - disfluent_scores))

    results = {
        "contrastive_set": tsv_path,
        "n_pairs": len(df),
        "ranking_accuracy": accuracy,
        "mean_score_margin": mean_margin,
    }
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained TQE checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to saved model directory")
    parser.add_argument("--lang_pair", required=True, choices=["en-de", "en-es"])
    parser.add_argument("--domain", required=True, choices=["general", "edtech"])
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--contrastive_set", default=None,
        help="Path to TSV with columns: src, fluent_mt, disfluent_mt"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    model = TQEModel.from_pretrained(args.checkpoint).to(device)
    tokenizer = load_tokenizer(args.checkpoint)
    meta = load_meta(args.checkpoint)

    # Standard evaluation
    std_results = evaluate_standard(
        model, tokenizer,
        lang_pair=args.lang_pair,
        domain=args.domain,
        split=args.split,
        max_length=args.max_length,
        batch_size=args.batch_size,
        device=device,
        label=meta.get("label", "raw"),
        split_by=meta.get("split_by", "row"),
        seed=meta.get("seed", 42),
    )
    print("\n=== Standard Evaluation ===")
    for k, v in std_results.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Contrastive register evaluation (optional)
    if args.contrastive_set:
        if not Path(args.contrastive_set).exists():
            logger.warning("Contrastive set not found: %s", args.contrastive_set)
        else:
            con_results = evaluate_contrastive(
                model, tokenizer,
                tsv_path=args.contrastive_set,
                max_length=args.max_length,
                batch_size=args.batch_size,
                device=device,
            )
            print("\n=== Contrastive Register Evaluation ===")
            for k, v in con_results.items():
                print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
