"""Build pseudo-labelled QE training data for Spanish-English, in both directions, with licences that
allow commercial use. Runs in its own venv because unbabel-comet needs transformers 4:

    python3 -m venv .venv-labels && .venv-labels/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv-labels/bin/pip install unbabel-comet==2.2.7
    .venv-labels/bin/python src/make_labels.py              # writes data/processed/tqe-comet-v1.tsv

On this PC's CPU that takes most of a day; with a GPU it takes about 20 minutes. The Helm's Colab job
"COMET labels" (notebooks/make_labels_colab.ipynb) runs it on Colab and puts the TSV on Drive.

Steps:
  1. Sources: human-translated pairs from the MT project's mix-v3 pools (Tatoeba CC BY 2.0 FR,
     GlobalVoices CC BY 3.0, Europarl), leaving out every sentence of the register test set
     (data/register/candidates.tsv), so the test stays unseen.
  2. Three machine translations per source, from Helsinki-NLP's opus-mt models (CC BY 4.0), chosen
     to spread quality from good to bad:
       beam     beam search (4 beams): usually fluent and faithful
       sample   sampled word by word (temperature 1.0, top 50): plausible, often off in places
       noisy    the source with about 15% of its words dropped and two neighbours swapped, then beam
                search: omissions and garbled meaning, like a weak MT system
  3. Labels: COMET-22 (Unbabel/wmt22-comet-da, Apache 2.0) scores each translation against the human
     reference. The QE model learns to predict that score from the source and the MT alone.
     chrF against the reference is kept too, for checking the labels.
  4. Split by source sentence, 80/10/10: the three translations of a source share a split, so no test
     source is seen in training (the leak milestone 1 found in WMT21).

Output: one TSV, columns id, lp, source_set, system, src, mt, ref, comet, chrf, split. A translation
that repeats an earlier system's for the same source is kept once, so a source has one to three rows.
Translations are cached in <out>.mt.tsv, so a crash during scoring doesn't redo them.
"""
import argparse
import csv
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIX = ROOT.parent / "mt_transformer_model/spanish-english-transformer/data/data/mix-v3"
# sources per direction and register; Tatoeba is the closest to the app's sentences and the register set
PLAN = {"es-en": {"tatoeba": 4500, "globalvoices": 3000, "europarl": 1500},
        "en-es": {"tatoeba": 3000, "globalvoices": 2000, "europarl": 1000}}
MODELS = {"es-en": "Helsinki-NLP/opus-mt-es-en", "en-es": "Helsinki-NLP/opus-mt-en-es"}


def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def register_sentences() -> set:
    """Every Spanish and English sentence in the register test set, normalised."""
    out = set()
    with open(ROOT / "data/register/candidates.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            out.update(norm(row[k]) for k in ("es", "natural_en", "unnatural_en") if row.get(k))
    return out


def pick_sources(mix: Path, seed: int) -> list[dict]:
    held = register_sentences()
    rng = random.Random(seed)
    used, rows = set(), []
    for lp, plan in PLAN.items():
        for name, n in plan.items():
            es = (mix / "pools" / f"{name}.es").read_text(encoding="utf-8").splitlines()
            en = (mix / "pools" / f"{name}.en").read_text(encoding="utf-8").splitlines()
            idx = list(range(len(es)))
            rng.shuffle(idx)
            taken = 0
            for i in idx:
                if taken == n:
                    break
                words = len(es[i].split())
                src, ref = (es[i], en[i]) if lp == "es-en" else (en[i], es[i])
                if not 3 <= words <= 40 or norm(es[i]) in held or norm(en[i]) in held:
                    continue
                # Tatoeba often gives one English sentence several Spanish translations, so checking the
                # Spanish alone would let an English source in twice.
                if norm(es[i]) in used or norm(src) in used:
                    continue
                used.update((norm(es[i]), norm(src)))
                rows.append({"lp": lp, "source_set": name, "src": src, "ref": ref})
                taken += 1
    return rows


def damage(sentence: str, rng: random.Random) -> str:
    words = sentence.split()
    kept = [w for w in words if rng.random() > 0.15] or words[:1]
    if len(kept) > 3:
        i = rng.randrange(len(kept) - 1)
        kept[i], kept[i + 1] = kept[i + 1], kept[i]
    return " ".join(kept)


def translate(rows: list[dict], lp: str, seed: int, batch: int = 24) -> None:
    import torch
    from transformers import MarianMTModel, MarianTokenizer

    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = MarianTokenizer.from_pretrained(MODELS[lp])
    model = MarianMTModel.from_pretrained(MODELS[lp]).to(device).eval()
    mine = [r for r in rows if r["lp"] == lp]
    t0 = time.time()
    for start in range(0, len(mine), batch):
        part = mine[start:start + batch]
        for system in ("beam", "sample", "noisy"):
            inputs = [damage(r["src"], rng) if system == "noisy" else r["src"] for r in part]
            enc = tok(inputs, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            kw = {"do_sample": True, "temperature": 1.0, "top_k": 50, "num_beams": 1} if system == "sample" else {"num_beams": 4}
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=160, **kw)
            for r, text in zip(part, tok.batch_decode(out, skip_special_tokens=True)):
                r[system] = text.strip()
        done = start + len(part)
        if done % (batch * 20) < batch:
            rate = done / (time.time() - t0)
            print(f"  {lp}: {done}/{len(mine)} sources translated ({rate:.1f}/s)", flush=True)


def flat(s: str) -> str:
    """One line, no tabs: the TSV is read with quoting off (sentences contain quote marks)."""
    return " ".join(s.split())


def split_of(src: str, seed: int) -> str:
    """Stable 80/10/10 split from a hash of the source sentence."""
    import hashlib
    h = int(hashlib.sha1(f"{seed}:{norm(src)}".encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else "validation" if h < 90 else "test"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", default=str(MIX), help="the MT project's mix-v3 folder")
    ap.add_argument("--out", default=str(ROOT / "data/processed/tqe-comet-v1.tsv"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N sources (a quick test)")
    ap.add_argument("--batch", type=int, default=16, help="COMET batch size on a CPU (four times this on a GPU)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    import torch
    gpu = torch.cuda.is_available()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = out.with_suffix(".mt.tsv")
    fields = ["lp", "source_set", "src", "ref", "beam", "sample", "noisy"]

    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"))
        print(f"{len(rows)} translated sources from {cache}")
    else:
        rows = pick_sources(Path(args.mix), args.seed)
        if args.limit:
            rows = [r for lp in PLAN for r in rows if r["lp"] == lp][: args.limit]
        print(f"{len(rows)} sources: " + ", ".join(f"{lp} {sum(r['lp'] == lp for r in rows)}" for lp in PLAN))
        for lp in PLAN:
            translate(rows, lp, args.seed, batch=96 if gpu else 24)
        with open(cache, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
            w.writeheader()
            for r in rows:
                w.writerow({k: flat(r[k]) for k in fields})

    import sacrebleu
    from comet import download_model, load_from_checkpoint

    # One row per distinct translation: on a short source, sampling or the damaged input often gives
    # the beam translation again, and a copy would only double that example's weight.
    items = []
    for r in rows:
        seen = set()
        for s in ("beam", "sample", "noisy"):
            if r[s].strip() and r[s].strip() not in seen:
                seen.add(r[s].strip())
                items.append({"src": r["src"], "mt": r[s], "ref": r["ref"], "_row": r, "_system": s})
    print(f"{len(items)} distinct translations of {len(rows)} sources", flush=True)
    model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    t0 = time.time()
    scores = model.predict([{k: it[k] for k in ("src", "mt", "ref")} for it in items],
                           batch_size=args.batch * 4 if gpu else args.batch, gpus=1 if gpu else 0,
                           progress_bar=False).scores
    print(f"scored {len(items)} translations in {time.time() - t0:.0f}s", flush=True)

    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
        w.writerow(["id", "lp", "source_set", "system", "src", "mt", "ref", "comet", "chrf", "split"])
        for n, (it, score) in enumerate(zip(items, scores)):
            r = it["_row"]
            chrf = sacrebleu.sentence_chrf(it["mt"], [r["ref"]]).score
            w.writerow([f"Q{n:06d}", r["lp"], r["source_set"], it["_system"], flat(r["src"]), flat(it["mt"]), flat(r["ref"]),
                        f"{score:.4f}", f"{chrf:.1f}", split_of(r["src"], args.seed)])
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
