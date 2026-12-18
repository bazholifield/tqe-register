"""The rule checks in front of the quality model (src/guards.py): each catches its kind of broken
translation and lets ordinary good ones through, including names, numbers spelled differently and
the words both languages share."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from guards import check, copied_run, guarded, numbers  # noqa: E402


@pytest.mark.parametrize("src, mt, reason", [
    ("No quiero oírte decir una palabra más.", "No quiero oírte decir una palabra más.", "untranslated"),
    ("Olvidé el paraguas en el autobús.", "I left my umbrella en el autobús.", "half"),
    ("She has been working here since March.", "Ella has been working aquí desde marzo.", "half"),
    ("Mi hermana tiene catorce años.", "My sister is forty.", "numbers"),
    ("This offer expires on August 15, 1999.", "Esta oferta expira el 15 de agosto de 1989.", "numbers"),
    ("No conozco a aquellos hombres.", "I know those men.", "negation"),
    ("They say that he is the richest person in the world.", "Dicen que no es la persona más rica del mundo.",
     "negation"),
])
def test_each_rule_catches_its_kind(src, mt, reason):
    assert check(src, mt) == reason


@pytest.mark.parametrize("src, mt", [
    ("Olvidé el paraguas en el autobús.", "I left my umbrella on the bus."),
    ("Mi hermana tiene catorce años.", "My sister is 14."),                         # digits for words
    ("Tengo veintidós años.", "I'm twenty-two."),                                   # one word, two parts
    ("Doscientas personas vinieron.", "Two hundred people came."),
    ("Ganó 1.000 euros.", "He won 1,000 euros."),                                   # separators
    ("Trabajé con Denis de Rougemont en Ginebra.", "I worked with Denis de Rougemont in Geneva."),  # a name
    ("No vi a nadie.", "I didn't see anybody."),                                    # double negative
    ("Nunca lo he visto.", "I've never seen it."),
    ("Quiero un libro.", "I want a book."),                                         # "un" isn't a number
    ("He decidido irme.", "I have decided to leave."),                              # "he" is shared
])
def test_good_translations_pass(src, mt):
    assert check(src, mt) is None


def test_names_dont_count_as_copied_words():
    assert copied_run("Visité La Paz con Juan.", "I visited La Paz with Juan.") == []
    assert copied_run("Olvidé el paraguas en el autobús.", "I left my umbrella en el autobús.") == ["en", "el", "autobús"]


def test_number_words_and_digits_meet():
    assert numbers("veintidós") == numbers("22") - numbers("22") + numbers("twenty two")
    assert numbers("quinientos") == numbers("five hundred")


def test_rules_can_be_chosen_one_by_one():
    assert check("No conozco a aquellos hombres.", "I know those men.", ("numbers",)) is None


def test_guarded_scorer_zeroes_only_what_breaks_a_rule():
    score = guarded(lambda sources, translations: [0.9] * len(sources))
    assert score(["Mi hermana tiene catorce años.", "Olvidé el paraguas."],
                 ["My sister is forty.", "I forgot the umbrella."]) == [0.0, 0.9]
