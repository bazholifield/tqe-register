"""Rule checks that run before the quality model and turn down translations it can't see are broken.

Round 1 (tqe_comet) ranks translations well but scores an untranslated sentence above 0.9, and round 2,
trained to turn such things down, lost ranking and register skill doing it (ROADMAP milestone 4). These
four rules catch the mechanical failures for free, so round 1 can keep doing what it's good at:

  untranslated   the "translation" is mostly the source's own words (a copy)
  half           two or more words in a row copied from the source ("I left my umbrella en el autobús")
  numbers        the numbers differ, written in digits or in words ("catorce" and "forty")
  negation       one side says no and the other doesn't ("No conozco a aquellos hombres", "I know those men")

On the round 2 test split, the four together turn down 2.6% of good translations (COMET 0.88 or more)
and 14% of those under 0.6; of the 80 hand-written pairs, none of the right ones and 29 of the 32
wrong ones of these four kinds (round 2 alone: 22).
Spanish "¿no?" tags and double negatives make negation the least exact; drop it with rules=... if needed.

The language lists come from the MT project's data cleaning (build_mix_v3.py), copied, not imported,
so this project stands alone.

    check("Olvidé el paraguas en el autobús.", "I left my umbrella en el autobús.")   # "half"
    python src/guards.py                    # how often each rule fires on the round 2 data and pairs
    python src/guards.py --checkpoint <round 1 best_model> --limit 200   # with the model behind them
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

WORD = re.compile(r"\w+", re.UNICODE)

# Frequent function words that the other language doesn't share (from build_mix_v3.py).
ES_WORDS = set("""de la que el en y los se del las un por con una su para es al lo como más pero sus le ya
este porque esta entre cuando muy sobre también hasta hay donde quien desde todo nos durante todos uno
les ni contra otros ese eso ante ellos esto antes algunos qué unos yo otro otras otra él tanto esa estos
mucho quienes nada muchos cual poco ella estar estas algunas algo nosotros mi mis tú te ti tu tus ellas
vosotros os está están estás estoy estaba era fue han ha había ser soy eres tiene tengo tienes puede
puedo hace así cómo dónde cuándo porqué aquí ahora siempre nunca bien sí voy va vas vamos quiero""".split())
EN_WORDS = set("""the of and to in is that it for was on with as be at by this had not are but from or have an
they which you were her she there would their we him his been when who will more if out so said what up
its about into than them can only other some could these may then do does any my now such like our over
even most made after also did many before must through back where much your way well down should because
each just those how why too very make still own see get here both being under never same another know
while might us off since against go came right take i am didn doesn isn wasn aren weren haven hasn
couldn wouldn shouldn""".split())
SHARED = {"a", "no", "he", "has", "son", "sin", "me", "don"}   # words both languages use

# Number words, each to its value(s), compared as a multiset. "One", "un", "una" and "uno" are left out:
# they're mostly articles and pronouns ("this one", "un libro"). "Veintidós" and "twenty-two" both give
# 20 and 2; "doscientos" and "two hundred" both give 2 and 100.
_EN_NUM = {w: v for v, w in enumerate("zero _ two three four five six seven eight nine ten eleven twelve thirteen "
                                       "fourteen fifteen sixteen seventeen eighteen nineteen".split()) if v != 1}
_EN_NUM.update({"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
                "ninety": 90, "hundred": 100, "hundreds": 100, "thousand": 1000, "thousands": 1000,
                "million": 10**6, "millions": 10**6, "billion": 10**9})
_ES_NUM = {w: v for v, w in enumerate("cero _ dos tres cuatro cinco seis siete ocho nueve diez once doce trece "
                                       "catorce quince dieciseis diecisiete dieciocho diecinueve".split()) if v != 1}
_ES_NUM.update({"veinte": 20, "treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70,
                "ochenta": 80, "noventa": 90, "cien": 100, "ciento": 100, "cientos": 100, "mil": 1000,
                "miles": 1000, "millon": 10**6, "millones": 10**6})
_ES_COMPOUND = {**{"veinti" + w: (20, v) for w, v in _ES_NUM.items() if 2 <= v <= 9}, "veintiuno": (20,),
                "veintiun": (20,), "veintiuna": (20,)}
_ES_HUNDREDS = {f"{stem}cient{end}": v for stem, v in (("dos", 2), ("tres", 3), ("cuatro", 4), ("seis", 6),
                ("sete", 7), ("ocho", 8), ("nove", 9)) for end in ("os", "as")}
_ES_HUNDREDS.update({"quinientos": 5, "quinientas": 5})

NEG_EN = re.compile(r"\b(?:not|never|no|nobody|nothing|nowhere|none|neither|nor|cannot)\b|n[’']t\b", re.I)
NEG_ES = re.compile(r"\b(?:no|nunca|jamás|nadie|nada|ninguno|ninguna|ningún|ni|tampoco)\b", re.I)

RULES = ("untranslated", "half", "numbers", "negation")
ALL_RULES = RULES


def _plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


def tokens(s: str) -> list[str]:
    return WORD.findall(s.lower())


def _spanishness(s: str) -> int:
    toks = tokens(s)
    return sum(t in ES_WORDS for t in toks) - sum(t in EN_WORDS for t in toks)


def source_language(src: str, mt: str = "") -> str:
    """'es' or 'en': whichever of the two sentences looks more Spanish is the Spanish one. Comparing them
    settles short sources with no listed function word ("No vi a nadie" beside "I didn't see anybody")."""
    a, b = _spanishness(src), _spanishness(mt)
    if a != b:
        return "es" if a > b else "en"
    return "es" if re.search(r"[ñáéíóú¿¡]", src.lower()) else "en"


def untranslated(src: str, mt: str) -> bool:
    a, b = set(tokens(src)), set(tokens(mt))
    return len(a | b) >= 4 and len(a & b) / len(a | b) > 0.6


def copied_run(src: str, mt: str) -> list[str]:
    """The longest run of words the translation copies from the source, not counting names.

    A word only counts if it could be translated: not a name (capitalised, except as the first word), not
    a number, not a word both languages share. "Denis de Rougemont" copies one countable word ("de"),
    "en el autobús" copies three.
    """
    src_toks = tokens(src)
    words = WORD.findall(mt)
    countable = [not w.isdigit() and w.lower() not in SHARED and (i == 0 or not w[0].isupper())
                 for i, w in enumerate(words)]
    low = [w.lower() for w in words]
    src_grams = {tuple(src_toks[i:j]) for i in range(len(src_toks)) for j in range(i + 1, min(i + 9, len(src_toks)) + 1)}
    best: list[str] = []
    for i in range(len(low)):
        for j in range(i + 1, min(i + 9, len(low)) + 1):
            if tuple(low[i:j]) not in src_grams:
                break
            run = [w for w, c in zip(words[i:j], countable[i:j]) if c]
            if len(run) > len(best):
                best = run
    return best


def numbers(s: str) -> Counter:
    """Every number in a sentence, from digits and from number words, as a multiset of values."""
    s = re.sub(r"(?<=\d)[.,  ](?=\d{3}\b)", "", s)          # 1,000 and 1.000
    out = Counter(int(d) for d in re.findall(r"\d+", s))
    for w in re.findall(r"[^\W\d_]+", _plain(s)):
        if w in _EN_NUM:
            out[_EN_NUM[w]] += 1
        elif w in _ES_NUM:
            out[_ES_NUM[w]] += 1
        elif w in _ES_COMPOUND:
            out.update(_ES_COMPOUND[w])
        elif w in _ES_HUNDREDS:
            out.update((_ES_HUNDREDS[w], 100))
    return out


def check(src: str, mt: str, rules: tuple[str, ...] = RULES) -> str | None:
    """The first rule the translation breaks, or None if it passes them all."""
    if "untranslated" in rules and untranslated(src, mt):
        return "untranslated"
    if "half" in rules and len(copied_run(src, mt)) >= 2:
        return "half"
    if "numbers" in rules and numbers(src) != numbers(mt):
        return "numbers"
    if "negation" in rules:
        spanish_source = source_language(src, mt) == "es"
        neg_src = (NEG_ES if spanish_source else NEG_EN).search(src)
        neg_mt = (NEG_EN if spanish_source else NEG_ES).search(mt)
        if bool(neg_src) != bool(neg_mt):
            return "negation"
    return None


def guarded(score, rules: tuple[str, ...] = RULES):
    """Wrap a scorer (sources, translations) -> scores so a translation that breaks a rule scores 0."""
    def run(sources, translations):
        scores = list(score(sources, translations))
        return [0.0 if check(s, t, rules) else x for s, t, x in zip(sources, translations, scores)]
    return run


# ---- measuring the rules ---------------------------------------------------------------------------
def _report(data_tsv: Path, rules: tuple[str, ...]) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import pandas as pd
    from meaning_eval import GOOD, PAIRS, read_tsv

    df = read_tsv(data_tsv, dtype={"src": str, "mt": str, "comet": str})
    test = df[df["split"] == "test"]
    real = test["comet"] != ""
    print(f"Rules on the test split of {data_tsv.name}:")
    for name in rules:
        fired = test.apply(lambda r: check(r["src"], r["mt"], (name,)) is not None, axis=1)
        good = real & (pd.to_numeric(test["comet"], errors="coerce") >= GOOD)
        line = [f"good translations (COMET >= {GOOD}) turned down {fired[good].mean():6.1%} of {good.sum()}"]
        for kind, group in test[~real].groupby("system"):
            verb = "passed" if kind.endswith("-ok") else "caught"
            rate = 1 - fired[group.index].mean() if kind.endswith("-ok") else fired[group.index].mean()
            line.append(f"{kind} {verb} {rate:.0%}")
        print(f"  {name:12} " + "; ".join(line))
    every = test.apply(lambda r: check(r["src"], r["mt"], rules), axis=1)
    bad = real & (pd.to_numeric(test["comet"], errors="coerce") < 0.6)
    print(f"  all of {', '.join(rules)}: good turned down {every[good].notna().mean():.1%}; "
          f"COMET under 0.6 turned down {every[bad].notna().mean():.1%} of {bad.sum()}")

    pairs = pd.read_csv(PAIRS, sep="\t", keep_default_na=False)
    pairs = pairs[pairs["status"] != "rejected"]
    pairs["wrong_rule"] = pairs.apply(lambda r: check(r["src"], r["wrong"], rules), axis=1)
    pairs["right_rule"] = pairs.apply(lambda r: check(r["src"], r["right"], rules), axis=1)
    print("\nHand-written pairs (wrong ones caught by a rule, by kind):")
    for kind, g in pairs.groupby("kind"):
        print(f"  {kind:9} {g['wrong_rule'].notna().sum()} of {len(g)}  "
              f"({', '.join(sorted(set(g['wrong_rule'].dropna())))})")
    print(f"  right ones turned down: {pairs['right_rule'].notna().sum()} of {len(pairs)}"
          + "".join(f"\n    {r.right_rule}: {r.src} | {r.right}" for r in pairs[pairs["right_rule"].notna()].itertuples()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--data", default=str(root / "data" / "processed" / "tqe-comet-v2.tsv"))
    ap.add_argument("--rules", default=",".join(RULES), help=f"comma-separated, from {', '.join(ALL_RULES)}")
    ap.add_argument("--checkpoint", help="also score with this model behind the rules (meaning_eval's measures)")
    ap.add_argument("--limit", type=int, default=0, help="with --checkpoint: rows per group, for a CPU")
    args = ap.parse_args()
    rules = tuple(r for r in args.rules.split(",") if r)
    _report(Path(args.data), rules)
    if args.checkpoint:
        import json
        import torch
        from meaning_eval import meaning_check
        from evaluation import _batch_predict                # the batching train.py's own check uses
        from model import TQEModel, load_tokenizer

        model = TQEModel.from_pretrained(args.checkpoint).eval()
        tokenizer = load_tokenizer(args.checkpoint)
        seen: dict[tuple[str, str], float] = {}           # each pair is scored once, for both runs

        def plain(sources, translations):
            todo = [(s, t) for s, t in zip(sources, translations) if (s, t) not in seen]
            if todo:
                scores = _batch_predict(model, tokenizer, [s for s, _ in todo], [t for _, t in todo], 160, 16,
                                        torch.device("cpu"))
                seen.update(zip(todo, scores))
            return [seen[(s, t)] for s, t in zip(sources, translations)]
        for name, scorer in (("model alone", plain), ("rules, then model", guarded(plain, rules))):
            out, _ = meaning_check(scorer, args.data, limit=args.limit)
            print(f"\n{name}:\n" + json.dumps({k: round(v, 3) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
