"""Summarise the judgments visitors left on the demo, next to the models'.

    hf download <LOG_REPO> --repo-type dataset --local-dir data/crowd
    python space/crowd.py data/crowd

Prints how often people agree with the annotation (by self-reported English level and by
category, against CometKiwi on the same items), position bias, and the items people most often
judge the other way, which are the ones worth rereading. Judgments under a second are dropped
as clicks without reading.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

TRIPLES = {t["id"]: t for t in json.loads((Path(__file__).parent / "triples.json").read_text(encoding="utf-8"))}
MIN_MS = 1000
MIN_JUDGMENTS = 5  # per item, before it's listed as disputed


def load(folder: Path) -> list[dict]:
    rows = [json.loads(line) for f in sorted(folder.rglob("*.jsonl")) for line in f.open(encoding="utf-8") if line.strip()]
    return [r for r in rows if r["ms"] >= MIN_MS and r["item"] in TRIPLES]


def share(rows: list[dict]) -> str:
    return f"{sum(r['chose_natural'] for r in rows) / len(rows):.0%} of {len(rows)}" if rows else "none"


def main():
    rows = load(Path(sys.argv[1]))
    if not rows:
        sys.exit("No judgments found.")
    print(f"{len(rows)} judgments from {len({r['session'] for r in rows})} visits\n")

    print("Agreement with the annotation, by English level")
    for level in ["Native speaker", "Fluent", "Learning English", None]:
        print(f"  {level or 'not given':<18} {share([r for r in rows if r['english'] == level])}")
    first = [r for r in rows if r["chose_natural"] == r["natural_first"]]
    print(f"\nPicked the first version {len(first) / len(rows):.0%} of the time (50% means no position bias)\n")

    fluent = [r for r in rows if r["english"] in ("Native speaker", "Fluent")]
    by_cat = defaultdict(list)
    for r in fluent:
        by_cat[r["category"]].append(r)
    print("Native and fluent visitors, by category (CometKiwi on the same judgments)")
    for cat, rs in sorted(by_cat.items()):
        kiwi = sum(TRIPLES[r["item"]]["cometkiwi"] for r in rs) / len(rs)
        print(f"  {cat:<14} people {share(rs):<12} CometKiwi {kiwi:.0%}")

    by_item = defaultdict(list)
    for r in fluent:
        by_item[r["item"]].append(r["chose_natural"])
    disputed = sorted(((sum(v) / len(v), k, len(v)) for k, v in by_item.items() if len(v) >= MIN_JUDGMENTS))[:15]
    print(f"\nItems native and fluent visitors most often judge the other way (at least {MIN_JUDGMENTS} judgments)")
    for agree, item, n in disputed:
        if agree >= 0.5:
            break
        t = TRIPLES[item]
        print(f"  {item} {agree:.0%} of {n} agree; CometKiwi {'agrees' if t['cometkiwi'] == 1 else 'disagrees'}")
        print(f"      natural:   {t['natural']}\n      unnatural: {t['unnatural']}")


if __name__ == "__main__":
    main()
