"""
register_eval.py — Milestone 3: do QE models prefer the natural translation?

For every accepted triple in data/register/candidates.tsv, a scorer rates (es, natural_en) and
(es, unnatural_en); the item passes when the natural version scores higher. Results are reported
per category and per severity, each with a 95% Wilson interval: with ~5-15 items per category a
bare percentage hides how little one more item would change it.

Scorers:
  tqe        a checkpoint from train.py (e.g. the EN-DE baseline, zero-shot on ES→EN)
  cometkiwi  Unbabel/wmt22-cometkiwi-da, the strong reference (needs `pip install unbabel-comet`
             and its licence accepted on Hugging Face)
  shorter    no model: prefers the shorter English. Unnatural versions are often wordier, so a
             model has to beat this before its accuracy says anything about naturalness

false_friend is a control (the unnatural version changes the meaning, so any QE model should
catch it); it is reported separately and left out of the "naturalness" overall.

Usage:
  python src/register_eval.py --scorer shorter
  python src/register_eval.py --scorer tqe --checkpoint checkpoints/ende_general_z/best_model
  python src/register_eval.py --scorer tqe --checkpoint ... --status accepted proposed   # dry runs
Each run also writes per-item scores to reports/register/ (a new file every time) for error analysis.
"""

import argparse
import logging
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
TRIPLES = ROOT / "data" / "register" / "candidates.tsv"
REPORTS = ROOT / "reports" / "register"
CONTROL = "false_friend"


# ---------------------------------------------------------------------------
# Scorers: each takes (sources, translations) and returns one score per pair
# ---------------------------------------------------------------------------

def tqe_scorer(checkpoint: str, max_length: int = 256, batch_size: int = 16):
    import torch

    from evaluation import _batch_predict
    from model import TQEModel, load_tokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TQEModel.from_pretrained(checkpoint).to(device)
    tokenizer = load_tokenizer(checkpoint)
    return lambda srcs, mts: _batch_predict(model, tokenizer, srcs, mts, max_length, batch_size, device)


def cometkiwi_scorer(batch_size: int = 16):
    try:
        from comet import download_model, load_from_checkpoint
    except ImportError as e:  # say what actually failed: a broken dependency looks the same as a missing package
        raise SystemExit(f"cometkiwi needs `pip install unbabel-comet` (and its licence accepted on Hugging Face): {e!r}")
    model = load_from_checkpoint(download_model("Unbabel/wmt22-cometkiwi-da"))

    def score(srcs, mts):
        data = [{"src": s, "mt": m} for s, m in zip(srcs, mts)]
        import torch
        return np.array(model.predict(data, batch_size=batch_size, gpus=1 if torch.cuda.is_available() else 0).scores)
    return score


def shorter_scorer():
    return lambda srcs, mts: -np.array([len(m) for m in mts], dtype=float)


# ---------------------------------------------------------------------------
# Scoring and reporting
# ---------------------------------------------------------------------------

def wilson(passed: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion; sensible even at n=3 or 100%."""
    if n == 0:
        return 0.0, 0.0
    p = passed / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def score_triples(df: pd.DataFrame, score) -> pd.DataFrame:
    df = df.copy()
    df["score_natural"] = score(df["es"].tolist(), df["natural_en"].tolist())
    df["score_unnatural"] = score(df["es"].tolist(), df["unnatural_en"].tolist())
    df["margin"] = df["score_natural"] - df["score_unnatural"]
    df["passed"] = np.where(df["margin"] > 0, 1.0, np.where(df["margin"] == 0, 0.5, 0.0))  # a tie is half
    return df


def table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for name, g in df.groupby(by):
        lo, hi = wilson(g["passed"].sum(), len(g))
        rows.append({by: name, "n": len(g), "accuracy": g["passed"].mean(), "ci_low": lo, "ci_high": hi,
                     "mean_margin": g["margin"].mean()})
    return pd.DataFrame(rows).sort_values("accuracy")


def overall(df: pd.DataFrame, label: str) -> dict:
    lo, hi = wilson(df["passed"].sum(), len(df))
    return {"category": label, "n": len(df), "accuracy": df["passed"].mean(), "ci_low": lo, "ci_high": hi,
            "mean_margin": df["margin"].mean()}


def blind_agreement(df: pd.DataFrame) -> str:
    """The human reference: how often the author, judging blind, picked the drafted natural version."""
    judged = df[df["blind_choice"].fillna("") != ""]
    if judged.empty:
        return "no blind judgments yet among these items"
    n = len(judged)
    intended = (judged["blind_choice"] == "intended").sum()
    lo, hi = wilson(intended, n)
    return f"{intended}/{n} = {intended / n:.0%} (95% CI {lo:.0%}–{hi:.0%}); both_fine {(judged['blind_choice'] == 'both_fine').sum()}"


def fmt(t: pd.DataFrame, key: str) -> str:
    lines = [f"| {key} | n | accuracy | 95% CI | mean margin |", "|---|---|---|---|---|"]
    for _, r in t.iterrows():
        lines.append(f"| {r[key]} | {r['n']} | {r['accuracy']:.0%} | {r['ci_low']:.0%}–{r['ci_high']:.0%} | {r['mean_margin']:+.3f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scorer", required=True, choices=["tqe", "cometkiwi", "shorter"])
    ap.add_argument("--checkpoint", help="model folder, for --scorer tqe")
    ap.add_argument("--triples", default=str(TRIPLES))
    ap.add_argument("--status", nargs="+", default=["accepted"], help="which rows to score (default: accepted)")
    ap.add_argument("--label", default="", help="a name for this run in the report file (e.g. ende_z)")
    ap.add_argument("--reports", default=str(REPORTS), help="folder for the per-item scores (Colab: on Drive)")
    args = ap.parse_args()

    df = pd.read_csv(args.triples, sep="\t", keep_default_na=False)
    df = df[df["status"].isin(args.status)]
    if df.empty:
        raise SystemExit(f"no triples with status {args.status}")
    logger.info("Scoring %d triples (%s) with %s", len(df), ", ".join(args.status), args.scorer)

    if args.scorer == "tqe":
        if not args.checkpoint:
            raise SystemExit("--scorer tqe needs --checkpoint")
        score = tqe_scorer(args.checkpoint)
    elif args.scorer == "cometkiwi":
        score = cometkiwi_scorer()
    else:
        score = shorter_scorer()
    scored = score_triples(df, score)

    natural = scored[scored["category"] != CONTROL]
    # Most unnatural versions are longer (an extra article, wordier phrasing), so "prefer the
    # shorter" alone gets ~70%. The items where length can't help are the honest test.
    not_longer = natural[natural["unnatural_en"].str.len() <= natural["natural_en"].str.len()]
    summary = pd.DataFrame([overall(natural, "naturalness (all but control)"),
                            overall(not_longer, "  … where the unnatural version isn't longer"),
                            overall(scored[scored["category"] == CONTROL], f"{CONTROL} (control)")])
    print(f"\n=== {args.scorer}{' ' + args.checkpoint if args.checkpoint else ''} · {len(scored)} triples ({', '.join(args.status)}) ===\n")
    print(fmt(summary, "category"), "\n")
    print(fmt(table(natural, "category"), "category"), "\n")
    print(fmt(table(natural, "severity"), "severity"), "\n")
    print("Human reference, blind agreement:", blind_agreement(scored))

    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = reports / f"{stamp}-{args.scorer}{'-' + args.label if args.label else ''}.tsv"
    cols = ["id", "category", "severity", "status", "es", "natural_en", "unnatural_en",
            "score_natural", "score_unnatural", "margin", "passed"]
    scored[cols].to_csv(out, sep="\t", index=False)
    print(f"\nPer-item scores: {out}")


if __name__ == "__main__":
    main()
