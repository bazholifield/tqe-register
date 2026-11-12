# Annotation guidelines: the Spanish-to-English register test set

The question this set answers: **does a quality-estimation model prefer the translation a fluent
English speaker would actually say over one that is accurate but unnatural?** Each item is a triple:

| Field | What it holds |
|---|---|
| `es` | A Spanish source sentence (from Tatoeba) |
| `natural_en` | What a fluent speaker would say. Not necessarily Tatoeba's reference: references are checked, and fixed when wrong |
| `unnatural_en` | The same meaning, rendered the way Spanish interference or overly literal translation produces it |

A model passes an item when it scores `natural_en` above `unnatural_en`. Results are reported per
category, because the interesting finding is *which* kinds of unnaturalness models miss.

Working file: `data/register/candidates.tsv` (one row per triple, with `id`, `category`,
`severity`, `status`, `source_set`, `reason`, `note`). Only rows with `status: accepted` go into the
test set.

## What counts

**In scope: naturalness and register.** Both translations mean the same thing; one is how English
speakers talk, the other isn't. A bilingual reader would understand both.

**Out of scope, except as controls: meaning errors.** If `unnatural_en` says something different
from the source (a mistranslation, an omission, an addition), it's an adequacy error. Standard QE
already measures those. False friends are kept as a small **control** category: they change the
meaning, so every model should get them right, which gives a baseline for the naturalness categories.

### Severity
- `unnatural`: grammatical English that no fluent speaker would choose (stilted, over-formal, wordy,
  word-for-word). **This is the core of the set** and should become the majority as it grows.
- `error`: ungrammatical or idiom-breaking interference ("Is raining", "depend of"). Still the same
  meaning, but closer to a learner error than to a register choice.

### Categories

| Category | What it is | Example (the unnatural version, for the natural one) |
|---|---|---|
| `calque` | A Spanish expression translated piece by piece | "I have twenty-three years" for "I'm twenty-three" |
| `article` | Spanish generic articles kept in English | "The love is a strong feeling" for "Love is a strong feeling" |
| `subject` | Spanish drops the dummy subject; English needs *it* | "Is raining" for "It's raining" |
| `preposition` | Spanish preposition carried over | "depend of", "married with", "arrive to" |
| `tense_aspect` | Spanish present and *desde hace* / *llevar* for ongoing states | "I live here since one year" for "I've lived here for a year" |
| `word_order` | Adjective after noun, adverb before object | "I like very much the dogs" for "I like dogs a lot" |
| `register` | Formality the English doesn't call for (*usted* as "sir/madam", slang made stiff) or the reverse | "Would you, sir, be so kind as to lend me…" for "Could you lend me…" |
| `literal` | Grammatical but mirrors the Spanish clause structure; wordy, stilted | "possesses a voice that is beautiful" for "has a beautiful voice" |
| `false_friend` | **Control.** A look-alike word with a different meaning | "embarrassed" for *embarazada* (pregnant) |

## How to judge an item

1. Read `es`. Do both English versions mean what it says? If `unnatural_en` changes the meaning,
   it's a `false_friend` control or it should be rejected.
2. Is `natural_en` really what you'd say? If Tatoeba's reference is off, fix it and say so in `note`
   (several already are: "library" for *librería*, a missing *ya*, the wrong tense).
3. Is `unnatural_en` *plausibly* produced by Spanish interference or literal MT? Don't keep
   strawmen nobody would write.
4. Is the contrast clean? One main phenomenon per item; mention any secondary one in `reason`.
5. Set `status` to `accepted`, `rejected`, or `revise` (with what to change in `note`).

### Judging in the Helm (from batch 2)

Open the project's **Labeling** tab in the Helm. Each `proposed` item comes up one at a time:

1. **Blind first.** You see the Spanish and the two English versions as A and B, in a random but
   stable order, without knowing which was drafted as natural. Press **1** (A is more natural),
   **2** (B), **3** (both fine) or **4** (both off). The choice is saved as `blind_choice`,
   relative to the draft's intent: `intended`, `other`, `both_fine` or `both_off`.
2. **Then the reveal.** Category, severity, reason and source appear, with the intended natural
   version marked. Judge the item with the steps above and press **a** (accepted), **r**
   (rejected) or **v** (revise), or **e** to edit any field first. The left and right arrow keys move between items.

`judged_at` records when you last saved an item. The share of `intended` among blind choices is
the agreement between the drafted contrasts and an independent judgment; it is shown in the tab
and belongs in the README. `both_fine` on an accepted item is worth a `note`: it is exactly the
"subtle pair" kind (R047) that makes the set interesting. Items judged before the tab existed
(R001–R048) have no blind choice.

Statuses: `proposed` (drafted, not yet judged), `accepted`, `rejected`, `revise`.

## Sources and licence

Spanish sentences come from [Tatoeba](https://tatoeba.org) (CC BY 2.0 FR; attribution kept here and
in the README). `source_set` says which part of the MT project's Tatoeba data each came from:
`tatoeba-heldout` sentences were never in the Spanish-to-English MT model's training data, so that model can be
scored on them fairly later; `tatoeba-pool` sentences were. Prefer held-out sources as the set grows.

## Status (November 2026)

**Complete for milestone 2: 164 drafted, 158 accepted, 6 rejected; 100 of 116 blind judgments matched the drafted natural version (86%).** The batch-by-batch record follows.

First batch: 48 candidates drafted by Claude and reviewed by the author: **47 accepted, 1 rejected**
(R029: the unnatural version read as acceptable British English, so the pair had no contrast). Five were
revised in review (R004, R008, R035, R036, R048). Accepted by category: calque 11, literal 5, false_friend 6, article 3, subject 3, preposition 4, tense_aspect 4, word_order 5, register 6.
Only 11 are `unnatural`; the next batches should focus on register, literal and collocation
items. The target is 150 to 300 accepted triples (ROADMAP Milestone 2).

Second batch: 41 candidates (R049–R089) proposed on 2026-10-28, aimed at the thin categories
(article 6, tense_aspect 6, preposition 5, word_order 5, register 5, calque 5, literal 5,
subject 4); 20 `unnatural`, 21 `error`. Subject and tense items are inherently ungrammatical, so
the unnatural share rises mainly through register, literal, article and word-order items. 11 come
from held-out sentences; the held-out Tatoeba set (500 sentences) is too small to supply targeted
items for every category, so the rest are from the pool. Judged blind in the Helm.

Third batch: 44 candidates (R090–R133) proposed on 2026-11-02: calque 7, literal 7, register 6,
article 5, word order 5, preposition 4, tense/aspect 4, subject 3, false-friend controls 3; 22
`unnatural`, 22 `error`; 9 from held-out sentences. Mostly collocations Spanish speakers carry over
(*cometer un error* as "commit an error", *prestar atención* as "lend attention"), slang made stiff,
and a few deliberately subtle pairs (R094, R098).

Fourth batch: 31 candidates (R134–R164) proposed on 2026-11-11, every one with an unnatural
version the same length as the natural one or shorter, for the categories where length explained
almost everything: register 8 (Spanish bare imperatives used as polite requests, "Pass me the salt"
for "Could you pass me the salt?", the reverse of batch 3's stiffness), article 8 (the indefinite
article dropped with professions and after tener, "He's dentist"), calque 7 ("give a walk", "make a
photo"), literal 7 ("What hour is it?", "How is this restaurant called?") and word order 1. The
register items are deliberately subtle: a bare imperative is fine between close family, so
`both_fine` is a legitimate answer.

**Length is a confound (found 2026-11-02).** In most triples the unnatural version is longer (an
extra article, wordier phrasing), so a scorer that simply prefers the shorter English gets 73% of
the accepted naturalness items right with no model at all, and 100% of register. Every result is
reported next to that baseline, plus accuracy on the items where the unnatural version isn't longer
(`src/register_eval.py`). From batch 4, aim for those: dropped articles ("I went to cinema"),
register that is too casual rather than too stiff ("Gimme the menu"), missing auxiliaries, and
calques that are shorter than the natural phrase.

Lessons from the first review, worth keeping in mind for later batches:
- The judge's dialect matters: an American judge may accept British usage as natural, and vice versa.
- Pragmatics can outrank literal accuracy (R048: "I will" keeps the commitment of *lo haré*).
- Subtle pairs where both versions are acceptable but one is clearly better (R047) are the most
  valuable kind, not noise.
