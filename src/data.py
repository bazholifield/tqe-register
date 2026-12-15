"""
data.py — Dataset loading, preprocessing, and tokenization for TQE.

Supports:
  --lang_pair en-de  --domain general   → WMT21 QE Task 1 DA scores
  --lang_pair en-es  --domain edtech    → Tatoeba proxy corpus (see TODOs)
  --lang_pair es-en | en-es | es-en+en-es  --domain comet  → COMET-22 pseudo-labels from
      src/make_labels.py (commercial-friendly licences; the TSV carries its own source-grouped split)

Each example is tokenized as: [CLS] src [SEP] mt [SEP]
Labels are DA scores normalized to [0, 1] (divide by 100).
"""

import argparse
import os
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TOKENIZER_NAME = "xlm-roberta-base"
DEFAULT_MAX_LENGTH = 256
SPLITS = {"train": 0.8, "validation": 0.1, "test": 0.1}


# ---------------------------------------------------------------------------
# Raw data loaders
# ---------------------------------------------------------------------------

def _load_ende_general(local_tsv: Optional[str] = None, label: str = "raw") -> pd.DataFrame:
    """
    Load WMT21 QE Task 1 sentence-level DA scores for EN-DE.

    Primary:  HuggingFace datasets hub (no login required).
    Fallback: local TSV with columns [src, mt, score].

    DATASET AVAILABILITY NOTE:
      The canonical WMT21 QE Task 1 data is hosted as 'RicardoRei/wmt-mqm-human-evaluation'
      or similar. Exact HF dataset id may shift between WMT releases; verify with:
        datasets.list_datasets(search='wmt qe')
      The fallback TSV path covers cases where hub access is unavailable.
    """
    if local_tsv and Path(local_tsv).exists():
        logger.info("Loading EN-DE data from local TSV: %s", local_tsv)
        df = pd.read_csv(local_tsv, sep="\t")
        _validate_tsv_columns(df)
        return df

    try:
        from datasets import load_dataset
        logger.info("Loading WMT21 QE Task 1 EN-DE from HuggingFace hub...")
        # DESIGN NOTE: HF dataset id and split names may need updating.
        # wmt21_qe_shared_task is a community upload; confirm before production use.
        raw = load_dataset("RicardoRei/wmt-da-human-evaluation", split="train")
        df = pd.DataFrame({
            "src": raw["src"],
            "mt": raw["mt"],
            # 'raw' is the 0–100 direct assessment score (normalised to [0, 1] in preprocess).
            # 'score' is the z-score: each annotator's scores standardised, which removes
            # harsh-vs-lenient rater bias. WMT's QE shared tasks evaluate against z-scores.
            "score": raw["raw"] if label == "raw" else raw["score"],
            "lp": raw["lp"],
            "year": raw["year"],
        })
        df = df[(df["lp"] == "en-de") & (df["year"] == 2021)].reset_index(drop=True)
        return df[["src", "mt", "score"]]
    except Exception as exc:
        raise RuntimeError(
            "Could not load WMT21 EN-DE QE data from HuggingFace hub. "
            "Provide --local_tsv with columns [src, mt, score] as fallback. "
            f"Original error: {exc}"
        ) from exc


def _load_enes_edtech() -> pd.DataFrame:
    """
    Load Tatoeba EN-ES corpus as a proxy for EdTech / language-learning register.

    TODO (data pipeline — three steps before this is usable for training):
      (a) GENERATE MT OUTPUT: Run each Tatoeba English sentence through an MT system
          (NLLB-200 via HuggingFace 'facebook/nllb-200-distilled-600M', or DeepL API)
          and store the output as the 'mt' column. The current loader yields
          reference translations, which are NOT appropriate QE training targets.
      (b) GENERATE PSEUDO-LABELS: Score each (src, mt) pair with CometKiwi
          (Unbabel/wmt22-cometkiwi-da) to produce silver quality scores.
          These will be noisy but sufficient for initial fine-tuning.
      (c) HAND-ANNOTATED CONTRASTIVE SET: Collect or crowdsource a small set
          (~200–500 examples) of (src, fluent_mt, disfluent_mt) triples where
          the distinction is register/naturalness rather than adequacy.
          This is the evaluation surface that standard QE benchmarks miss.
          See evaluation.py --contrastive_set for the evaluation protocol.

    DESIGN NOTE for word-level QE:
      Tatoeba sentences are short and pedagogically clean — a good fit for word-level
      OK/BAD annotation since alignments are tighter. When adding the word-level head
      (see model.py), prefer this domain as the annotation target over news MT.
    """
    try:
        from datasets import load_dataset
        logger.info("Loading Tatoeba EN-ES from HuggingFace hub...")
        raw = load_dataset("Helsinki-NLP/tatoeba_mt", language_pair="eng-spa", split="test")
        df = pd.DataFrame({
            "src": raw["sourceString"],
            # PLACEHOLDER: 'mt' column should be replaced with actual MT output (see TODO above).
            "mt": raw["targetString"],
            # PLACEHOLDER: scores should be replaced with CometKiwi pseudo-labels (see TODO above).
            "score": [0.5] * len(raw),
        })
        logger.warning(
            "EN-ES edtech data loaded with PLACEHOLDER mt and score columns. "
            "See TODO in _load_enes_edtech() before using for training."
        )
        return df
    except Exception as exc:
        raise RuntimeError(
            "Could not load Tatoeba EN-ES from HuggingFace hub. "
            f"Original error: {exc}"
        ) from exc


def _load_comet(data_tsv: Optional[str], lang_pair: str) -> pd.DataFrame:
    """The TSV src/make_labels.py writes: opus-mt translations of three qualities, scored by COMET-22
    against a human reference. lang_pair picks a direction, or "es-en+en-es" for both in one model.
    Round 2 (src/add_meaning_errors.py) has a score column of its own, because its added errors are
    scored by rule and have no COMET score.
    Quoting is off because sentences contain quote marks (make_labels writes it that way)."""
    if not data_tsv or not Path(data_tsv).exists():
        raise FileNotFoundError(f"COMET labels not found at {data_tsv!r}: run src/make_labels.py, or point "
                                "data_tsv at the Drive copy (Helm/datasets/tqe-comet-v1.tsv)")
    df = pd.read_csv(data_tsv, sep="\t", quoting=3, escapechar="\\", keep_default_na=False,
                     dtype={"src": str, "mt": str})
    wanted = lang_pair.split("+")
    df = df[df["lp"].isin(wanted)].reset_index(drop=True)
    df["score"] = df["score" if "score" in df else "comet"].astype(float)
    logger.info("COMET labels: %d rows (%s), mean %.3f", len(df), ", ".join(wanted), df["score"].mean())
    return df[["src", "mt", "score", "split", "lp", "system"]]


def _validate_tsv_columns(df: pd.DataFrame) -> None:
    required = {"src", "mt", "score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Local TSV missing required columns: {missing}")


# ---------------------------------------------------------------------------
# Preprocessing and tokenization
# ---------------------------------------------------------------------------

def _normalize_scores(scores: pd.Series, label: str = "raw") -> pd.Series:
    """
    Normalize DA scores to [0, 1].

    WMT DA scores are in [0, 100]. CometKiwi scores are already in [0, 1].
    We detect the range and divide by 100 only when needed.

    DESIGN NOTE: When mixing label sources (human DA vs. CometKiwi pseudo-labels)
    in the same training run, verify that normalization is consistent. A mismatch
    here will silently hurt Pearson/Spearman without obvious error signals.
    """
    if label in ("z", "comet"):  # already on their own scale (COMET-22 is roughly 0 to 1, a few above 1)
        return scores
    if scores.max() > 1.0:
        return scores / 100.0
    return scores


def _split_dataframe(df: pd.DataFrame, seed: int = 42, split_by: str = "row") -> dict[str, pd.DataFrame]:
    """80/10/10 split. split_by="source" keeps every translation of a source sentence in the same
    split. WMT21 EN-DE has only ~1,000 source sentences, each translated by ~13 MT systems, so a
    row-level split puts every test sentence's source in training too, and the model can score
    "how hard is this sentence" instead of "how good is this translation"."""
    if split_by == "source":
        sources = pd.Series(df["src"].unique()).sample(frac=1, random_state=seed).tolist()
        n = len(sources)
        cut1, cut2 = int(n * SPLITS["train"]), int(n * SPLITS["train"]) + int(n * SPLITS["validation"])
        groups = {"train": set(sources[:cut1]), "validation": set(sources[cut1:cut2]), "test": set(sources[cut2:])}
        return {name: df[df["src"].isin(g)].sample(frac=1, random_state=seed).reset_index(drop=True)
                for name, g in groups.items()}
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    n = len(df)
    train_end = int(n * SPLITS["train"])
    val_end = train_end + int(n * SPLITS["validation"])
    return {
        "train": df.iloc[:train_end],
        "validation": df.iloc[train_end:val_end],
        "test": df.iloc[val_end:],
    }


def preprocess(
    df: pd.DataFrame,
    tokenizer,
    max_length: int,
    lang_pair: str,
    domain: str,
    label: str = "raw",
) -> Dataset:
    """
    Tokenize (src, mt) pairs and attach metadata.

    Input format: [CLS] src [SEP] mt [SEP]
    XLM-RoBERTa uses this naturally via text/text_pair tokenizer arguments.

    DESIGN NOTE for word-level QE:
      Word-level OK/BAD labels must align with the subword tokenization of the 'mt'
      span specifically. The current encoding does not expose the offset of where
      the MT tokens begin in input_ids. When adding the word-level head, either:
        (a) Store the index of the second [SEP] token per example, or
        (b) Tokenize src and mt separately and manually concatenate, preserving
            per-token provenance. Option (b) is cleaner for the word-level head.
    """
    df = df.copy()
    df["score"] = _normalize_scores(df["score"], label)
    df["lang_pair"] = lang_pair
    df["domain"] = domain

    def tokenize_batch(batch):
        encoded = tokenizer(
            batch["src"],
            batch["mt"],
            max_length=max_length,
            truncation=True,  # no padding here: the Trainer's collator pads each batch to its
            return_tensors=None,  # longest pair, which is several times faster than padding to 256
        )
        encoded["label"] = batch["score"]
        encoded["lang_pair"] = batch["lang_pair"]
        encoded["domain"] = batch["domain"]
        return encoded

    dataset = Dataset.from_pandas(df[["src", "mt", "score", "lang_pair", "domain"]])
    # src and mt are kept after tokenization for inspection and contrastive eval.
    dataset = dataset.map(tokenize_batch, batched=True)
    dataset = dataset.rename_column("score", "_score_raw")
    dataset = dataset.rename_column("label", "labels")
    return dataset


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_data(
    lang_pair: str,
    domain: str,
    tokenizer_name: str = TOKENIZER_NAME,
    max_length: int = DEFAULT_MAX_LENGTH,
    local_tsv: Optional[str] = None,
    seed: int = 42,
    label: str = "raw",
    split_by: str = "row",
    data_tsv: Optional[str] = None,
) -> DatasetDict:
    """
    Main entry point. Returns a DatasetDict with train/validation/test splits.

    Each example contains:
      input_ids, attention_mask, labels (float), lang_pair (str), domain (str)

    label:    "raw" (DA 0–100 → [0, 1]) or "z" (z-scores, EN-DE only)
    split_by: "row" (the original split) or "source" (no source sentence in two splits)
    """
    if domain == "comet":
        df = _load_comet(data_tsv, lang_pair)
    elif lang_pair == "en-de" and domain == "general":
        df = _load_ende_general(local_tsv=local_tsv, label=label)
    elif lang_pair == "en-es" and domain == "edtech":
        df = _load_enes_edtech()
    else:
        raise ValueError(
            f"Unsupported combination: lang_pair={lang_pair}, domain={domain}. "
            "Supported: (en-de, general) | (en-es, edtech) | (es-en, en-es or es-en+en-es, comet)"
        )

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if "split" in df.columns:  # the COMET TSV comes split by source already (make_labels.split_of)
        splits = {name: df[df["split"] == name].sample(frac=1, random_state=seed).reset_index(drop=True)
                  for name in ("train", "validation", "test")}
    else:
        splits = _split_dataframe(df, seed=seed, split_by=split_by)

    dataset_dict = DatasetDict({
        split_name: preprocess(split_df, tokenizer, max_length, lang_pair, domain, label)
        for split_name, split_df in splits.items()
    })

    logger.info(
        "Dataset loaded: lang_pair=%s domain=%s | train=%d val=%d test=%d",
        lang_pair, domain,
        len(dataset_dict["train"]),
        len(dataset_dict["validation"]),
        len(dataset_dict["test"]),
    )
    return dataset_dict


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load and preprocess TQE data.")
    parser.add_argument("--lang_pair", required=True, choices=["en-de", "en-es"])
    parser.add_argument("--domain", required=True, choices=["general", "edtech"])
    parser.add_argument("--local_tsv", default=None, help="Fallback TSV for EN-DE data")
    parser.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", default="raw", choices=["raw", "z"])
    parser.add_argument("--split_by", default="row", choices=["row", "source"])
    parser.add_argument(
        "--output_dir", default=None,
        help="If set, save processed DatasetDict to disk at this path"
    )
    args = parser.parse_args()

    dataset = load_data(
        lang_pair=args.lang_pair,
        domain=args.domain,
        max_length=args.max_length,
        local_tsv=args.local_tsv,
        seed=args.seed,
        label=args.label,
        split_by=args.split_by,
    )
    print(dataset)

    if args.output_dir:
        dataset.save_to_disk(args.output_dir)
        logger.info("Saved processed dataset to %s", args.output_dir)
