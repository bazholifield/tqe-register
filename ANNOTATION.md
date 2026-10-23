# Annotation guidelines: the ES→EN register test set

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

| Category | What it is | Example (unnatural → natural) |
|---|---|---|
| `calque` | A Spanish expression translated piece by piece | "I have twenty-three years" → "I'm twenty-three" |
| `article` | Spanish generic articles kept in English | "The love is a strong feeling" → "Love is a strong feeling" |
| `subject` | Spanish drops the dummy subject; English needs *it* | "Is raining" → "It's raining" |
| `preposition` | Spanish preposition carried over | "depend of", "married with", "arrive to" |
| `tense_aspect` | Spanish present + *desde hace* / *llevar* for ongoing states | "I live here since one year" → "I've lived here for a year" |
| `word_order` | Adjective after noun, adverb before object | "I like very much the dogs" → "I like dogs a lot" |
| `register` | Formality the English doesn't call for (*usted* as "sir/madam", slang made stiff) or the reverse | "Would you, sir, be so kind as to lend me…" → "Could you lend me…" |
| `literal` | Grammatical but mirrors the Spanish clause structure; wordy, stilted | "possesses a voice that is beautiful" → "has a beautiful voice" |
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

## Sources and licence

Spanish sentences come from [Tatoeba](https://tatoeba.org) (CC BY 2.0 FR; attribution kept here and
in the README). `source_set` says which part of the MT project's Tatoeba data each came from:
`tatoeba-heldout` sentences were never in the ES→EN MT model's training data, so that model can be
scored on them fairly later; `tatoeba-pool` sentences were. Prefer held-out sources as the set grows.

## Status (October 2026)

First batch: 48 candidates drafted by Claude and reviewed by the author: **47 accepted, 1 rejected**
(R029: the ✗ version read as acceptable British English, so the pair had no contrast). Five were
revised in review (R004, R008, R035, R036, R048). Accepted by category: calque 11, literal 5, false_friend 6, article 3, subject 3, preposition 4, tense_aspect 4, word_order 5, register 6.
Only 11 are `unnatural`; the next batches should focus on register, literal and collocation
items. The target is 150–300 accepted triples (ROADMAP Milestone 2).

Lessons from the first review, worth keeping in mind for later batches:
- The judge's dialect matters: an American judge may accept British usage as natural, and vice versa.
- Pragmatics can outrank literal accuracy (R048: "I will" keeps the commitment of *lo haré*).
- Subtle pairs where both versions are acceptable but one is clearly better (R047) are the most
  valuable kind, not noise.
