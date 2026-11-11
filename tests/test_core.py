"""The things that silently broke before: the split leak, the empty tokenizer, label scaling,
and the register scoring that every published number depends on."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data import _normalize_scores, _split_dataframe  # noqa: E402
from register_eval import score_triples, shorter_scorer, table, wilson  # noqa: E402


def _wmt_like(n_sources=50, systems=13):
    """Like WMT21 EN-DE: every source sentence translated by many systems."""
    return pd.DataFrame([{"src": f"source {s}", "mt": f"mt {s}-{k}", "score": 50.0}
                         for s in range(n_sources) for k in range(systems)])


def test_source_split_never_puts_one_source_in_two_splits():
    parts = _split_dataframe(_wmt_like(), split_by="source")
    seen = [set(parts[name]["src"]) for name in ("train", "validation", "test")]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])
    assert sum(len(p) for p in parts.values()) == 50 * 13


def test_row_split_leaks_which_is_why_it_isnt_used():
    parts = _split_dataframe(_wmt_like(), split_by="row")
    assert set(parts["test"]["src"]) & set(parts["train"]["src"])


def test_label_scaling():
    assert _normalize_scores(pd.Series([0.0, 50.0, 100.0])).tolist() == [0.0, 0.5, 1.0]
    z = pd.Series([-1.5, 0.0, 2.0])
    assert _normalize_scores(z, label="z").tolist() == z.tolist()  # z-scores are never divided by 100


def test_tokenizer_guard_refuses_a_near_empty_vocabulary(tmp_path, monkeypatch):
    import model

    class Tiny(list):
        pass
    monkeypatch.setattr(model.AutoTokenizer, "from_pretrained", lambda *a, **k: Tiny(range(10)))
    with pytest.raises(RuntimeError, match="unk"):
        model.load_tokenizer(str(tmp_path))


def test_wilson_interval():
    lo, hi = wilson(10, 10)
    assert hi == 1.0 and 0.69 < lo < 0.73      # all 10 right still leaves room for doubt
    lo, hi = wilson(5, 10)
    assert 0.23 < lo < 0.24 and 0.76 < hi < 0.77


def _triples():
    return pd.DataFrame([
        {"category": "calque", "es": "a", "natural_en": "I'm hungry", "unnatural_en": "I have hunger"},
        {"category": "article", "es": "b", "natural_en": "He's a dentist", "unnatural_en": "He's dentist"},
        {"category": "literal", "es": "c", "natural_en": "What time is it", "unnatural_en": "What hour is it"},
    ])


def test_shorter_baseline_and_ties():
    scored = score_triples(_triples(), shorter_scorer())
    assert scored["passed"].tolist() == [1.0, 0.0, 0.5]  # a tie counts as half
    t = table(scored, "category").set_index("category")
    assert t.loc["article", "accuracy"] == 0.0 and t.loc["calque", "n"] == 1


def test_a_model_that_prefers_natural_text_passes_everything():
    def oracle(srcs, mts):
        natural = set(_triples()["natural_en"])
        return np.array([1.0 if m in natural else 0.0 for m in mts])
    assert score_triples(_triples(), oracle)["passed"].tolist() == [1.0, 1.0, 1.0]
