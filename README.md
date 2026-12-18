# Register-aware quality estimation for Spanish to English

Quality estimation (QE) models score a machine translation without a reference. They're trained on
human judgments of adequacy (does the English say what the Spanish says?), so a translation can
score well while sounding nothing like a fluent speaker: *"How many years do you have?"* for
*¿Cuántos años tienes?* means the right thing and no one would say it. For a language-learning app,
that's the failure that matters, because learners copy what they read.

**[Explore the test set](https://huggingface.co/spaces/bazholifield/tqe-register)**: judge items yourself and see how each model ranked them.

This project builds the test that measures whether QE models notice the difference. The short
answer: the strongest open model mostly does, except for register (how formal or polite the English
is), which it barely distinguishes.

## The test set

`data/register/candidates.tsv` holds triples of a Spanish sentence (from Tatoeba), a natural English
translation, and an English translation that is accurate but unnatural in the way Spanish
interference or literal MT makes it. A model passes an item when it scores the natural version
higher. Every triple was written or checked by hand, and judged **blind** first (two versions in a
random order, without knowing which was drafted as natural). Guidelines: [ANNOTATION.md](ANNOTATION.md).

| Category | Accepted | Example of the unnatural version |
|---|---|---|
| calque | 30 | "I have twenty-three years" (*tengo veintitrés años*) |
| literal | 24 | "How is this restaurant called?" (*¿cómo se llama?*) |
| register | 23 | "Would you be so kind as to tell me…" for a plain question; "Give me a glass of milk" as a request |
| article | 22 | "The health is the wealth"; "He's dentist" |
| word order | 16 | "He likes very much music" |
| preposition | 13 | "I've been thinking in you" (*pensar en*) |
| tense / aspect | 12 | "I know her since a long time" (*desde hace*) |
| subject | 10 | "Is difficult to learn a foreign language" |
| false friend (control) | 8 | "My uncle is actually staying in Hong Kong" for *actualmente* (currently) |

**158 triples**: 150 naturalness items (64 grammatical but unnatural, 86 ungrammatical interference) and 8 false-friend controls. False friends change
the meaning, so any QE model should catch them; they're a control, reported separately. Judging
blind, I picked the drafted natural version in **100 of 116 items (86%)**; most of the rest I judged
both fine, and those pairs are kept as the hardest cases.

### Length is a confound

Unnatural versions are usually longer: an extra article, a wordier clause, an added "sir". A scorer
that simply prefers the shorter English gets 62% of the 150 naturalness items right. So every result is
reported next to that baseline, and separately on the 69 items where the unnatural version isn't
longer (dropped articles, bare imperatives used as requests, same-length calques like "give a
walk"). There the baseline scores 18%, so a model can only do well by noticing naturalness.

## Results

How often each scorer rates the natural version higher, on all 158 triples (95% Wilson intervals).
CometKiwi (`Unbabel/wmt22-cometkiwi-da`) is the strong reference; the EN-DE model is my baseline below,
used zero-shot on Spanish to English.

| | Prefer shorter | EN-DE model | CometKiwi |
|---|---|---|---|
| Naturalness, all 150 items | 62% | 63% (55 to 70) | **87%** (81 to 92) |
| … where length can't help (69) | 18% | 64% (52 to 74) | **86%** (75 to 92) |
| Grammatical but unnatural (64) | 80% | 53% (41 to 65) | 75% (63 to 84) |
| Ungrammatical interference (86) | 49% | 70% (59 to 78) | 97% (90 to 99) |
| False friends, control (8) | 56% | 62% | 100% |

| Category (n) | Prefer shorter | EN-DE model | CometKiwi |
|---|---|---|---|
| preposition (13) | 46% | 54% | 100% |
| word order (16) | 75% | 69% | 100% |
| subject (10) | 30% | 100% | 100% |
| article (22) | 61% | 45% | 95% |
| calque (30) | 73% | 63% | 93% |
| tense / aspect (12) | 21% | 75% | 92% |
| literal (24) | 75% | 62% | 79% |
| **register (23)** | 72% | 57% | **57%** |

- **CometKiwi notices naturalness, not just length.** It scores 86% on the items where the shorter
  version isn't the natural one, where the length baseline manages 18%.
- **Register is its blind spot.** At 57% it's close to chance, and its ten register misses go both
  ways: too formal ("I do not possess a single cent" for "I'm broke", "Would you permit me to speak
  with Pedro?") and too direct, the Spanish bare imperative used as a request ("Give me a glass of
  milk." for "Could I have a glass of milk?").
- **Unnatural is harder than ungrammatical.** CometKiwi catches 97% of interference errors but 75% of
  grammatical-but-unnatural English. My EN-DE model, trained on news and never on Spanish, is at
  chance on the unnatural items (53%) while catching 70% of the errors: it learned something like
  grammaticality, not naturalness.

For a language-learning app, that means a QE filter would block most interference errors but pass
English that sounds stiff or rude. Teaching a model register is the next step ([ROADMAP.md](ROADMAP.md)).
Per-item scores for error analysis are written by `register_eval.py` for every run.

## The baseline model

XLM-RoBERTa base with a regression head on the `[CLS]` token, trained on WMT21 English to German
direct-assessment scores ([`RicardoRei/wmt-da-human-evaluation`](https://huggingface.co/datasets/RicardoRei/wmt-da-human-evaluation)).

| Labels | Test Pearson r | Test Spearman ρ |
|---|---|---|
| Raw DA scores (0 to 100) | 0.204 | 0.215 |
| **z-scores** (per annotator) | **0.317** | **0.231** |

Tested on 1,358 pairs whose source sentences never appear in training. WMT21 has only about 1,000
source sentences, each translated by about 13 systems, so a row-level split put every test source in
training too; splitting by source fixed that. z-scores remove each annotator's harshness or leniency
and are the better target, as in WMT's own QE tasks.

## A commercially licensed model (Spanish and English, both directions)

The models above can't ship in a product, because the WMT data and CometKiwi carry non-commercial
terms. `src/make_labels.py` builds training data from sources that allow commercial use:

1. 15,000 human-translated sentence pairs from Tatoeba, GlobalVoices and Europarl (by way of the
   Spanish-English MT project's cleaned mix-v3), 9,000 translated Spanish to English and 6,000
   English to Spanish. No sentence of the register test set is among them.
2. Three opus-mt translations of each (CC BY 4.0), made to differ in quality: beam search, sampling,
   and beam search on a source with words dropped and swapped. A translation that repeats another
   for the same source is kept once.
3. COMET-22 (Apache 2.0) scores each translation against the human reference. The QE model then
   learns to predict that score from the source and the translation alone.
4. The split is by source sentence (80/10/10), so no test source is seen in training.

`configs/tqe_comet.yaml` trains XLM-R large on both directions at once. Like every run, it also
reports the register-test accuracy, so it can be compared with the table above.
The labelling takes most of a day on a CPU, so `notebooks/make_labels_colab.ipynb` runs it on a Colab
GPU, checks the labels and saves them to Drive.

**Results** (trained on Colab, Dec 14, 2026; 4 epochs, the last one best):

| On 4,039 test translations, sources never seen in training | Pearson | Spearman | Mean absolute error |
|---|---|---|---|
| `tqe_comet` | **0.872** | 0.845 | 0.059 |
| A model that sees only lengths and casing | 0.464 | | |

On the register test it prefers the natural version for 74% of the 150 items (95% interval 66 to 80) and 77% of the 69
where length can't help. That's above the EN-DE model (63% and 64%) and below CometKiwi (87% and 86%).
It catches 83% of interference errors and 62% of grammatical but unnatural English. On register
alone it gets 57%, the same as CometKiwi: it prefers the literal "Give me a glass of milk" to "Could
I have a glass of milk?".

**Use it to rank translations of a sentence, not to approve one.** Probes on up to 120 good test
translations each, edited by a script to be wrong:

| Change to a good translation | Scored below the original | Still scores above 0.9 |
|---|---|---|
| Wrong number | 99% | 84% |
| Wrong person (she for he, sister for brother) | 100% | 83% |
| Negation added | 100% | 43% |
| Not translated at all (the source, copied) | 19% | **100%** |

Given two translations, it nearly always picks the right one. But the score of a wrong one barely drops, and
an untranslated sentence scores as high as a good translation, because the training data has almost
no examples of either. Scores also run about 0.05 above COMET's.

### Round 2: learning to turn a translation down

`src/add_meaning_errors.py` adds the missing examples, 13,262 of them, to the same data:

| Added | Rows | Score |
|---|---|---|
| The source, not translated | 2,000 | 0.1 |
| A translation of an unrelated sentence | 1,500 | 0.1 |
| A translation of a similar sentence | 378 | half the original's |
| One number changed | 1,500 | half the original's |
| A "not" added or removed | 2,293 | half the original's |
| Another person (I and we, he and she, brother and sister) | 1,264 | half the original's |
| The same changes made in **both** languages, so the pair is still right | 4,327 | the original's |

The last row is what makes the others useful. An edit goes into the source or the translation at
random, and the edited sentences also appear in pairs that are right, so the model can't learn what
an edited sentence looks like: it has to compare the two languages. As a check, a word-counting
classifier that sees only one of the two sentences does little better than guessing (AUC 0.49 to 0.57 for
numbers, negation and person, where 0.5 is a coin toss), and a test keeps it that way.

The scores are set by rule, because COMET-22 misses these errors too: it gave "He wants to spend
time with his daughter" 0.93 for *Ella quiere pasar tiempo con su hija*.

Correlation can't show whether this works, so every run on this data also gets a meaning check
(`src/meaning_eval.py`). It sets a pass mark that lets through 95% of good translations, then counts how many
wrong ones stay below it. The hardest part of it is 80 hand-written pairs (`data/meaning/pairs.tsv`),
where 48 have kinds of error the model was never trained on directly. The round 1 model, as the one to beat:

| Hand-written wrong translations | Stopped by round 1 |
|---|---|
| Wrong number | 0 of 8 |
| Negation | 7 of 8 |
| Wrong person | 0 of 8 |
| Not translated | 0 of 8 |
| *Not in the training data:* wrong tense | 2 of 8 |
| the opposite ("more expensive" for *más barato*) | 2 of 8 |
| who did what to whom | 2 of 8 |
| something left out | 5 of 8 |
| half translated | 0 of 8 |
| one wrong word ("Tuesday" for *jueves*) | 0 of 8 |
| **All** | **18 of 80** |

### Round 2's result, and rules in front of round 1 instead

Round 2 (trained Dec 16, 2026) learned its lesson but not more: it stops 27 of the 32 hand-written errors
of the four kinds it trained on and 14 of the 48 others, but its correlation with COMET on ordinary test
rows fell from 0.872 to 0.824 and the register test from 74% to 68%. On the new kinds it does score the
wrong version below the right one in most pairs, by 0.03 to 0.09, which is too little to cross a pass
mark that has to let 95% of good translations through. Half-translated sentences ("I left my umbrella en
el autobús") score as high as correct ones.

So the model to use is round 1, with four rules in front of it (`src/guards.py`, no training): the
translation is mostly the source's own words; it copies two or more words in a row from the source
(names don't count); its numbers differ, in digits or words ("catorce" and "forty"); or one side says
no and the other doesn't.

| Hand-written wrong translations stopped | Round 1 | Round 2 | **Round 1 with the rules** |
|---|---|---|---|
| The four kinds round 2 trained on (32) | 7 | **27** | 22 |
| Six kinds no model trained on (48) | 11 | 14 | **19** |
| **All 80** | 18 | **41** | **41** |
| Right translations passed (80) | 79 | 79 | **80** |
| Correlation with COMET, register test | 0.872, 74% | 0.824, 68% | **0.872, 74%** (the same model) |

The rules catch every copied source and all eight half-translations, every generated number and
negation error in the test split, and turn down 2.6% of the test split's good translations (COMET 0.88
or more). Round 2 still has the edge on a wrong person ("she" for *él*), which no rule covers. Use the
two as separate answers: the rules say whether a translation is broken and why, and round 1's score
ranks the rest (a rule's 0 mixed into the score would pull its correlation down, from 0.93 to 0.74 on
a 100-row sample). The model numbers above come from `python src/guards.py --checkpoint <round 1>
--limit 100`, so the pass mark is set on 100 validation rows (0.889).

## Running it

```bash
pip install -r requirements.txt   # without a GPU, install CPU PyTorch first
python src/train.py --config configs/ende_general_z.yaml
python src/evaluation.py --checkpoint <model> --lang_pair en-de --domain general
python src/register_eval.py --scorer shorter                          # the baseline
python src/register_eval.py --scorer tqe --checkpoint <model>         # or --scorer cometkiwi
pytest

# the commercial-licence model: labels (most of a day on a CPU; unbabel-comet needs its own venv, see
# the script's docstring), then training on a GPU. notebooks/make_labels_colab.ipynb makes the labels
# on a Colab GPU in about half an hour.
.venv-labels/bin/python src/make_labels.py
python src/train.py --config configs/tqe_comet.yaml
python src/add_meaning_errors.py                                      # round 2's data, seconds on a CPU
python src/train.py --config configs/tqe_comet_v2.yaml
python src/meaning_eval.py --checkpoint <model>                       # does it turn down wrong translations?
python src/guards.py                                                  # how often each rule fires
python src/guards.py --checkpoint <model> --limit 100                 # the model with the rules in front
```

`space/` is the browser demo, a static page (`python space/make_data.py <reports>` rebuilds its
data from a run).
`register_eval.py` prints per-category and per-severity tables and writes per-item scores for error
analysis. The checkpoint saves how its data was built (`tqe_meta.json`), so evaluation rebuilds the
same split. `notebooks/register_eval_colab.ipynb` runs the full comparison on a Colab GPU.

## Licences

Code: MIT. Spanish sentences: [Tatoeba](https://tatoeba.org), CC BY 2.0 FR. The WMT DA data and
CometKiwi carry non-commercial terms, so the EN-DE models are for research only, and no training data
is redistributed here. The `tqe_comet` model's sources all allow commercial use with credit:
Tatoeba (CC BY 2.0 FR), GlobalVoices (CC BY 3.0), Europarl, Helsinki-NLP's opus-mt models (CC BY
4.0) and COMET-22 (Apache 2.0). Next steps are in [ROADMAP.md](ROADMAP.md).
