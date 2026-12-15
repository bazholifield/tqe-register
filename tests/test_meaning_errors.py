"""Round 2 of the training data (src/add_meaning_errors.py): the edits are grammatical and really change
the meaning, the two languages change together where they should, and nothing leaks between splits or
from the hand-made tests. The data checks run only once data/processed/tqe-comet-v2.tsv exists."""

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from add_meaning_errors import (ERRORS, GOOD, HALF_RIGHT, NOTHING_RIGHT, balanced, build, contradicts, edit_negation,  # noqa: E402
                                edit_number, he_she, i_we_they, negate_en, negate_es, pair_sentences)
from data import _load_comet  # noqa: E402
from make_labels import norm, register_sentences  # noqa: E402
from meaning_eval import meaning_check, read_tsv  # noqa: E402

DATA = ROOT / "data/processed/tqe-comet-v2.tsv"
PAIRS = ROOT / "data/meaning/pairs.tsv"


@pytest.mark.parametrize("before, after", [
    ("She is tired.", "She is not tired."), ("I like cheese.", "I don't like cheese."), ("He went home.", "He didn't go home."),
    ("She doesn't work here.", "She works here."), ("They didn't buy it.", "They bought it."), ("I can't swim.", "I can swim."),
    ("I don't have any money.", None), ("Isn't it late?", None), ("Don't go there.", None), ("He has decided to leave.", None),
    ("I only want one.", None), ("He wasn't there and didn't call.", None)])
def test_english_negation(before, after):
    got = negate_en(before)
    assert (got and got[0]) == after


@pytest.mark.parametrize("before, after", [
    ("Está cansada.", "No está cansada."), ("Me gusta el queso.", "No me gusta el queso."), ("No quiero ir.", "Quiero ir."),
    ("Tom no me lo ha dicho.", "Tom me lo ha dicho."), ("No hay nadie.", None), ("¿No quieres ir?", None),
    ("No creo que sea tarde.", None), ("Todavía no sé.", None), ("No.", None)])
def test_spanish_negation(before, after):
    got = negate_es(before)
    assert (got and got[0]) == after


def test_negation_needs_both_sides_to_agree():
    rng = random.Random(0)
    assert edit_negation("I want to go.", "Quiero ir.", rng)[:2] == ("I don't want to go.", "No quiero ir.")
    assert edit_negation("I don't want to go.", "Quiero ir.", rng) is None      # already wrong


def test_numbers_change_to_the_same_value_in_each_form():
    rng = random.Random(0)
    for _ in range(50):
        en, es, both, _ = edit_number("I have three brothers.", "Tengo 3 hermanos.", rng)
        word, digit = en.split()[2], es.split()[1]
        assert {"two": 2, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}[word] == int(digit) and both
        en, es, *_ = edit_number("It costs 10,500 dollars.", "Cuesta 10.500 dólares.", rng)
        assert en.split()[2].replace(",", "") == es.split()[1].replace(".", "") != "10500"
        assert en.split()[2][2] == "," and es.split()[1][2] == "."
    assert edit_number("I have a brother.", "Tengo un hermano.", rng) is None
    assert edit_number("We met at 5:30.", "Quedamos a las 5:30.", rng) is None


def test_he_and_she_only_change_where_the_spanish_says_which():
    assert he_she("He wants to go.", "Quiere ir.") is None          # "Quiere ir" is he and she
    assert he_she("He wants to go.", "Él quiere ir.")[:2] == ("She wants to go.", "Ella quiere ir.")
    assert he_she("I saw her with her dog.", "La vi a ella con su perro.")[0] == "I saw him with his dog."
    assert he_she("She is tired.", "Ella está cansada.")[1] is None  # "Él está cansada" would be ungrammatical


def test_i_we_they_stay_grammatical():
    for seed in range(20):
        rng = random.Random(seed)
        en, es, both, (old, new) = i_we_they("I'm learning French.", "Estoy aprendiendo francés.", rng)
        assert (en, es) == {"we": ("We're learning French.", "Estamos aprendiendo francés."),
                            "they": ("They're learning French.", "Están aprendiendo francés.")}[new] and both
        assert "was" not in i_we_they("I was late and I was tired.", "Llegué tarde y estaba cansado.", rng)[0]
        # only one of the two verbs would change, so this must not be passed off as still right
        assert not i_we_they("I think I know.", "Creo que lo sé.", rng)[2]
        assert i_we_they("I'm a teacher.", "Soy profesor.", rng) is None


def test_a_change_is_used_as_often_as_its_reverse():
    pool = [{"way": ("I", "they")}] * 9 + [{"way": ("they", "I")}] * 3 + [{"way": ("he", "she")}] * 4
    ways = [r["way"] for r in balanced(pool)]
    assert ways.count(("I", "they")) == ways.count(("they", "I")) == 3 and ("he", "she") not in ways


def _row(src, mt, split="train", comet=0.95, lp="es-en", ref=None):
    return {"id": "Q", "lp": lp, "source_set": "tatoeba", "system": "beam", "src": src, "mt": mt, "ref": ref or mt,
            "comet": comet, "chrf": "90", "split": split}


def test_build_changes_one_side_for_an_error_and_both_for_a_right_pair():
    rows = [_row("Tengo tres hermanos en Madrid.", "I have three brothers in Madrid.")]
    new = build(rows, set(), 1)
    by = {k: [r for r in new if r["system"] == k] for k in ("copy", "number", "number-ok")}
    assert by["number"] and by["number-ok"] and len(by["copy"]) == 1
    assert by["copy"][0]["mt"] == rows[0]["src"] and by["copy"][0]["score"] == NOTHING_RIGHT
    for r in by["number"]:
        assert (r["src"] == rows[0]["src"]) != (r["mt"] == rows[0]["mt"])     # exactly one side changed
        assert r["score"] == pytest.approx(HALF_RIGHT * 0.95) and r["comet"] == ""
    for r in by["number-ok"]:
        assert r["src"] != rows[0]["src"] and r["mt"] != rows[0]["mt"] and r["score"] == 0.95


def test_build_keeps_splits_and_hand_made_tests_apart():
    # every number the edit could choose already belongs to a test source, or is held out
    others = [_row(f"Tengo {n} hermanos.", f"I have {n} brothers.", "test") for n in "dos cuatro cinco seis siete ocho nueve".split()]
    rows = [_row("Tengo tres hermanos.", "I have three brothers.")] + others
    new = build(rows, {"tengo diez hermanos", "i have ten brothers"}, 1)
    home = {norm(r["src"]): r["split"] for r in rows}
    assert all(home.get(norm(r["src"]), r["split"]) == r["split"] for r in new)
    assert not any("diez" in r["src"] or "ten" in r["mt"].split() for r in new)


def test_contradicting_round_1_rows_are_found():
    assert contradicts(_row("Ella quiere salir.", "He wants to go out."))
    assert contradicts(_row("No estoy seguro.", "I'm sure."))
    assert not contradicts(_row("Quiere salir.", "He wants to go out."))
    assert not contradicts(_row("No quiero ir.", "I don’t want to go."))      # a curly apostrophe is still a "not"
    assert not contradicts(_row("Ella quiere salir.", "He wants to go out.", comet=0.5))   # already low


def test_hand_written_pairs():
    df = pd.read_csv(PAIRS, sep="\t", keep_default_na=False)
    assert len(df) == 80 and df["id"].is_unique and df.groupby(["kind", "lp"]).size().eq(4).all()
    assert (df["right"] != df["wrong"]).all() and (df["src"] != df["right"]).all()
    assert (df[df["kind"] == "copy"]["wrong"] == df[df["kind"] == "copy"]["src"]).all()
    assert set(df["trained"]) == {"yes", "no"} and set(df["status"]) <= {"proposed", "accepted", "rejected"}


def _write(path, rows):
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False, quoting=3, escapechar="\\")


def test_meaning_check_tells_a_careful_scorer_from_a_careless_one(tmp_path):
    rows = [{**_row(f"Fuente {i}.", f"Source {i}.", split, 0.9 + i / 1000), "score": 0.9} for split in ("validation", "test") for i in range(60)]
    rows += [{**_row(f"Malo {i}.", f"Wrong {i}.", "test"), "system": "number", "comet": "", "score": 0.45} for i in range(40)]
    rows += [{**_row(f"Malo {i}.", f"Wrong person {i}.", "test"), "system": "person", "comet": "", "score": 0.45} for i in range(5)]
    _write(tmp_path / "d.tsv", rows)
    pairs = pd.read_csv(PAIRS, sep="\t", keep_default_na=False)
    wrong = set(zip(pairs["src"], pairs["wrong"]))
    jitter = lambda m: (sum(map(ord, m)) % 50) / 1000   # noqa: E731
    careful = lambda S, M: np.array([0.3 if (s, m) in wrong or "Wrong" in m else 0.9 + jitter(m) for s, m in zip(S, M)])  # noqa: E731
    careless = lambda S, M: np.array([0.9 + jitter(m) for m in M])  # noqa: E731
    good, _ = meaning_check(careful, tmp_path / "d.tsv")
    bad, _ = meaning_check(careless, tmp_path / "d.tsv")
    assert good["number_caught"] == good["handwritten_trained_caught"] == good["handwritten_new_caught"] == 1
    assert bad["number_caught"] < 0.3 and bad["handwritten_new_caught"] < 0.3
    assert good["good_passed"] > 0.9 and "person_caught" not in good         # too few rows to report


# ---------------------------------------------------------------------------
# The real file
# ---------------------------------------------------------------------------
needs_data = pytest.mark.skipif(not DATA.exists(), reason="data/processed/tqe-comet-v2.tsv not built yet")


@pytest.fixture(scope="module")
def v2():
    return read_tsv(DATA, dtype={"src": str, "mt": str, "comet": str})


@needs_data
def test_v2_keeps_every_split_apart_and_the_hand_made_tests_out(v2):
    assert v2["id"].is_unique and v2["score"].between(0, 1.1).all()
    assert v2.assign(k=v2["src"].map(norm)).groupby("k")["split"].nunique().max() == 1
    new = v2[v2["comet"] == ""]
    held = register_sentences() | pair_sentences()
    assert not new["src"].map(norm).isin(held).any() and not new["mt"].map(norm).isin(held).any()
    learned = v2[v2["split"] != "test"]
    assert not learned["src"].map(norm).isin(held).any()
    assert not v2.duplicated(["src", "mt", "lp"]).any()


@needs_data
def test_v2_errors_score_low_and_their_right_twins_high(v2):
    for kind in ERRORS:
        rows = v2[v2["system"] == kind]
        assert len(rows) > 300 and rows["score"].max() <= HALF_RIGHT * 1.02
    twins = v2[v2["system"].str.endswith("-ok")]
    assert len(twins) > 3000 and twins["score"].min() >= GOOD
    assert (v2[v2["system"] == "copy"]["src"] == v2[v2["system"] == "copy"]["mt"]).all()


@needs_data
@pytest.mark.parametrize("kind", ["number", "negation", "person"])
@pytest.mark.parametrize("side", ["en", "es"])
def test_v2_one_side_alone_does_not_give_an_error_away(v2, kind, side):
    """A model that reads only the English, or only the Spanish, should be close to guessing (0.5)."""
    pytest.importorskip("sklearn")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    wrong = v2[v2["system"] == kind]
    right = v2[(v2["system"] == kind + "-ok") | (v2["system"].isin(["beam", "sample"]) & (v2["score"] >= GOOD) & v2["ref"].isin(wrong["ref"]))]
    x = pd.concat([wrong.assign(y=1), right.assign(y=0)])
    text = x["mt"].where((x["lp"] == "es-en") == (side == "en"), x["src"])
    train = x["split"] == "train"
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"(?u)\b\w+\b")
    model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(vec.fit_transform(text[train]), x["y"][train])
    auc = roc_auc_score(x["y"][~train], model.predict_proba(vec.transform(text[~train]))[:, 1])
    assert auc < 0.65, f"{kind}: the {side} side alone reaches {auc:.2f}"


@needs_data
def test_v2_loads_for_training():
    df = _load_comet(str(DATA), "es-en+en-es")
    assert df["score"].notna().all() and set(df["split"]) == {"train", "validation", "test"}
    assert (df[df["system"] == "copy"]["score"] == NOTHING_RIGHT).all()
