"""Does a QE model turn down a translation that means something else?

Correlation with COMET can't show this: the first commercial model had a test Pearson of 0.87 and still
scored an untranslated sentence above 0.9. So this asks the question an app would ask:

  1. Set a pass mark that lets through 95% of good translations (COMET 0.88 or more, validation split).
  2. How many wrong translations stay below it? Counted for
       - the test rows src/add_meaning_errors.py made, by kind of error. The model trained on the same
         kinds, so this only shows that it learned the lesson;
       - data/meaning/pairs.tsv, 80 hand-written pairs. Six of their ten kinds (tense, opposites, who
         did what to whom, missing information, half-translated, one wrong word) are never trained on
         directly. That number says whether it learned to compare meanings.

train.py runs this at the end of every run whose data has meaning errors. By hand, for any checkpoint:

    python src/meaning_eval.py --checkpoint <best_model folder> --data data/processed/tqe-comet-v2.tsv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parent.parent
PAIRS = ROOT / "data" / "meaning" / "pairs.tsv"
GOOD = 0.88            # the same line add_meaning_errors.py draws
LET_THROUGH = 0.95
FEWEST = 30            # don't report a kind with fewer test rows than this


def read_tsv(path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", quoting=3, escapechar="\\", keep_default_na=False, **kw)


def meaning_check(score, data_tsv, lang_pair: str = "es-en+en-es", limit: int = 0) -> tuple[dict, pd.DataFrame]:
    """(metrics, every hand-written pair with its two scores). `score` takes (sources, translations).
    limit: at most this many rows from each group, for a quick look on a CPU."""
    df = read_tsv(data_tsv, dtype={"src": str, "mt": str, "comet": str})
    df = df[df["lp"].isin(lang_pair.split("+"))]
    real = df["comet"] != ""            # rows COMET scored; the rest were labelled by rule
    good = real & (pd.to_numeric(df["comet"], errors="coerce") >= GOOD)

    def run(rows: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        if limit and len(rows) > limit:
            rows = rows.sample(limit, random_state=0)
        return np.asarray(score(rows["src"].tolist(), rows["mt"].tolist())), rows

    mark = float(np.quantile(run(df[good & (df["split"] == "validation")])[0], 1 - LET_THROUGH))
    test = df[df["split"] == "test"]
    scores, rows = run(test[real[test.index]])
    comet = rows["comet"].astype(float).to_numpy()
    out = {"comet_rows_pearson": float(pearsonr(scores, comet)[0]),     # comparable with round 1's test_pearson_r
           "pass_mark": mark,
           "good_passed": float((scores[comet >= GOOD] >= mark).mean())}
    for kind, group in test[~real[test.index]].groupby("system"):
        if len(group) < FEWEST:
            continue
        s = run(group)[0]
        out[f"{kind.replace('-ok', '')}_{'edited_right_passed' if kind.endswith('-ok') else 'caught'}"] = float(
            (s >= mark).mean() if kind.endswith("-ok") else (s < mark).mean())

    pairs = pd.read_csv(PAIRS, sep="\t", keep_default_na=False)
    pairs = pairs[pairs["lp"].isin(lang_pair.split("+")) & (pairs["status"] != "rejected")].copy()
    for side in ("right", "wrong"):
        pairs[side + "_score"] = score(pairs["src"].tolist(), pairs[side].tolist())
    pairs["caught"] = pairs["wrong_score"] < mark
    pairs["lower"] = pairs["wrong_score"] < pairs["right_score"]
    for name, group in (("trained", pairs[pairs["trained"] == "yes"]), ("new", pairs[pairs["trained"] == "no"])):
        out[f"handwritten_{name}_caught"] = float(group["caught"].mean())
    out["handwritten_right_passed"] = float((pairs["right_score"] >= mark).mean())
    return out, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/processed/tqe-comet-v2.tsv"))
    ap.add_argument("--lang_pair", default="es-en+en-es")
    ap.add_argument("--max_length", type=int, default=160)
    ap.add_argument("--limit", type=int, default=0, help="at most this many rows from each group (a quick look on a CPU)")
    ap.add_argument("--out", help="also write the hand-written pairs with their scores here (TSV)")
    args = ap.parse_args()
    from register_eval import tqe_scorer
    out, pairs = meaning_check(tqe_scorer(args.checkpoint, args.max_length), args.data, args.lang_pair, args.limit)
    for k, v in out.items():
        print(f"{k:34} {v:.3f}")
    print("\nhand-written pairs   caught   below the right one   mean right   mean wrong")
    for kind, g in pairs.groupby("kind", sort=False):
        print(f"{kind:10} {g['trained'].iloc[0]:>8} {g['caught'].sum():5}/{len(g)} {g['lower'].sum():16}/{len(g)} "
              f"{g['right_score'].mean():16.3f} {g['wrong_score'].mean():12.3f}")
    if args.out:
        pairs.to_csv(args.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
