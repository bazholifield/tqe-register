"""The COMET-labelled training data (src/make_labels.py): it survives the round trip through the TSV,
splits by source, and never contains a register test sentence. The data checks run only once
data/processed/tqe-comet-v1.tsv exists."""

import csv
import random
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data import _load_comet  # noqa: E402
import make_labels  # noqa: E402
from make_labels import damage, flat, norm, pick_sources, register_sentences, split_of  # noqa: E402

COLUMNS = ["id", "lp", "source_set", "system", "src", "mt", "ref", "comet", "chrf", "split"]
DATA = ROOT / "data/processed/tqe-comet-v1.tsv"


def _write(path, rows):
    """The same writer settings as make_labels.main."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
        w.writerow(COLUMNS)
        w.writerows(rows)


def test_quotes_backslashes_and_tabs_survive_the_tsv(tmp_path):
    tricky = 'He said "no" \\ then\tleft.\n'
    path = tmp_path / "labels.tsv"
    _write(path, [
        ["Q000000", "es-en", "tatoeba", "beam", flat('Dijo "no".'), flat(tricky), "ref", "0.8123", "61.0", "train"],
        ["Q000001", "en-es", "tatoeba", "noisy", "Hello.", "Hola.", "Hola.", "0.95", "100.0", "test"],
        ["Q000002", "es-en", "europarl", "sample", "NA", "null", "None", "0.40", "20.0", "validation"],
    ])
    df = _load_comet(str(path), "es-en")
    assert list(df["mt"]) == ['He said "no" \\ then left.', "null"]
    assert df.loc[1, "src"] == "NA"       # not read as a missing value
    assert df["score"].tolist() == [0.8123, 0.40]
    assert len(_load_comet(str(path), "es-en+en-es")) == 3


def test_missing_file_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="make_labels"):
        _load_comet(str(tmp_path / "nope.tsv"), "es-en")


def test_split_is_stable_and_roughly_80_10_10():
    sents = [f"Sentence number {i}." for i in range(5000)]
    splits = [split_of(s, 42) for s in sents]
    assert splits == [split_of(s, 42) for s in sents]
    share = {name: splits.count(name) / len(splits) for name in ("train", "validation", "test")}
    assert 0.77 < share["train"] < 0.83 and 0.08 < share["validation"] < 0.12
    assert split_of("Hola, ¿qué tal?", 42) == split_of("hola qué tal", 42)   # by normalised text


def test_damage_drops_and_swaps_words_but_never_empties():
    rng = random.Random(0)
    s = "the quick brown fox jumps over the lazy dog today"
    damaged = [damage(s, rng) for _ in range(50)]
    assert all(d.strip() for d in damaged)
    assert sum(d != s for d in damaged) > 40
    assert all(set(d.split()) <= set(s.split()) for d in damaged)
    assert damage("Hola", rng) == "Hola"


def test_a_source_with_two_translations_is_picked_once(tmp_path, monkeypatch):
    pools = tmp_path / "pools"
    pools.mkdir()
    es = ["Dejó el libro en la mesa.", "Dejó el libro sobre la mesa.", "Mi gato ve la televisión."]
    en = ["He left the book on the table.", "He left the book on the table.", "My cat watches TV."]
    (pools / "tatoeba.es").write_text("\n".join(es), encoding="utf-8")
    (pools / "tatoeba.en").write_text("\n".join(en), encoding="utf-8")
    monkeypatch.setattr(make_labels, "PLAN", {"en-es": {"tatoeba": 3}})
    picked = [r["src"] for r in pick_sources(tmp_path, seed=0)]
    assert sorted(picked) == ["He left the book on the table.", "My cat watches TV."]


needs_data = pytest.mark.skipif(not DATA.exists(), reason="run src/make_labels.py first")


@pytest.fixture(scope="module")
def labels():
    return pd.read_csv(DATA, sep="\t", quoting=3, escapechar="\\", keep_default_na=False)


@needs_data
def test_no_source_in_two_splits(labels):
    assert (labels.groupby("src")["split"].nunique() == 1).all()


@needs_data
def test_one_to_three_distinct_translations_per_source_and_sane_scores(labels):
    assert set(labels["system"]) == {"beam", "sample", "noisy"}
    assert labels.groupby(["lp", "src"]).size().between(1, 3).all()
    assert not labels.duplicated(["lp", "src", "mt"]).any()
    assert labels["comet"].between(0, 1.05).all()
    mean = labels.groupby("system")["comet"].mean()
    assert mean["beam"] > mean["sample"] and mean["beam"] > mean["noisy"]


@needs_data
def test_no_register_test_sentence_in_the_training_data(labels):
    held = register_sentences()
    for col in ("src", "ref"):
        assert not {norm(s) for s in labels[col]} & held, f"a register sentence is in {col}"
