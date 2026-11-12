"""Build space/triples.json for the demo: every accepted triple with how each scorer judged it.

    python space/make_data.py <shorter.tsv> <ende_z.tsv> <cometkiwi.tsv>

The TSVs are the per-item reports register_eval.py writes (the final run's are on Drive in
Helm/runs/tqe-register/<run>/reports/). The demo needs no model at run time: it only shows
these stored judgments next to the visitor's own.
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def readable(reason: str) -> str:
    """The annotation notes use shorthand arrows and plus signs; the demo shows them in words."""
    return reason.replace(" → ", " as ").replace(" + ", " plus ")


def passed(path: str) -> dict[str, float]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: float(r["passed"]) for r in csv.DictReader(f, delimiter="\t")}


def main():
    shorter, ende, kiwi = (passed(p) for p in sys.argv[1:4])
    with open(ROOT / "data" / "register" / "candidates.tsv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["status"] == "accepted"]
    out = [{"id": r["id"], "category": r["category"], "severity": r["severity"], "es": r["es"],
            "natural": r["natural_en"], "unnatural": r["unnatural_en"], "reason": readable(r["reason"]),
            "cometkiwi": kiwi[r["id"]], "ende": ende[r["id"]], "shorter": shorter[r["id"]]}
           for r in rows]
    (Path(__file__).parent / "triples.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(out)} triples written")


if __name__ == "__main__":
    main()
