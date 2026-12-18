# Roadmap

**Goal:** find out whether translation quality-estimation (QE) models notice when a translation is correct but unnatural (a calque, the wrong register, word-for-word phrasing), build the test that measures it, and try to teach a model the difference.

**Now:** milestone 3's result is in the README: CometKiwi prefers the natural version 87% of the time (86% where length can't help) but is near chance on register (57%), and the EN-DE baseline is at chance on grammatical-but-unnatural items. Next: going public, then teaching a model register (milestones 4 to 5). Separately, for lang-feed: a commercially licensed Spanish-English QE model, trained on Dec 14, 2026 (test Pearson 0.872, 74% on the register test). It ranks translations well but can't yet approve one alone: it gives untranslated text top marks. Round 2 (Dec 16) turns down the four kinds of error it was trained on but ranks and judges register less well, so the model to use is round 1 with four rules in front of it (`src/guards.py`): together they stop as many hand-written errors as round 2 (41 of 80) and keep round 1's ranking and register scores (milestone 4).

## 1. An honest EN-DE baseline · Done
- XLM-RoBERTa regression model and Trainer loop with Pearson/Spearman/MAE; contrastive evaluation protocol
- Found why `evaluate.py` reported 0.0017: transformers 5 builds an empty tokenizer instead of raising. Fixed (`model.load_tokenizer`), and `train.py` re-checks predictions after saving
- Found a split leak (1,002 source sentences, every test source also in training); added `split_by: source`
- z-score labels, dynamic padding, pinned library versions for local and Colab
- Trained both baselines on the source-grouped split: raw labels 0.204 / 0.215, **z-scores 0.317 / 0.231** (test Pearson / Spearman)
- Still open: put the numbers in context with published WMT21 QE results (cited, not reproduced); optionally more WMT years, mean pooling, `xlm-roberta-large`

**Done when:** the baseline is defensible in an interview: the split is justified and the numbers reproduce from a clean clone.

## 2. The register test set (Spanish to English) · Done · 158 accepted, 86% blind agreement
- `ANNOTATION.md`: what counts as a naturalness/register error vs a meaning error; nine categories (calque, article, subject, preposition, tense/aspect, word order, register, literal, false-friend control) and how to judge an item
- Triples of (Spanish source, natural English, correct-but-unnatural English): Claude drafts candidates from Tatoeba, you write, fix and judge every one. First batch reviewed: 47 accepted, 1 rejected, 5 revised
- Labeling tab in the Helm: one item at a time, keyboard-driven, judged **blind** (A/B, then the intent is revealed); blind agreement becomes a reported number *(done)*
- Batch 2: 41 candidates aimed at the thin categories, 20 grammatical-but-unnatural *(proposed, to judge)*
- Batch 3: 44 candidates, half grammatical-but-unnatural (collocations, slang made stiff, subtle pairs) *(judged)*
- Batch 4: 31 candidates, all with the unnatural version no longer than the natural one (bare imperatives as requests, dropped articles, same-length calques, literal questions) *(judged: 29 accepted)*
- Next batches: items where the unnatural version is **not longer** than the natural one (dropped articles, too-casual register, missing auxiliaries), since length alone predicts 73% of the current set; held-out sentences where the 500-sentence held-out set allows
- Optional: a second annotator on 50 triples, and agreement (Cohen's kappa)

**Done when:** 150 to 300 accepted triples you'd defend line by line, each with a category and a one-line reason.

## 3. Do QE models notice? (then go public) · In progress
- Ranking accuracy per category for the EN-DE model (zero-shot on Spanish to English) and CometKiwi as a strong reference (Colab; accept CometKiwi's licence on Hugging Face first) *(`src/register_eval.py` built Nov 2026: per category and severity with 95% Wilson intervals, the "prefer the shorter" baseline, a length-controlled line, and your blind agreement as the human reference. Dry run on the 47 accepted with the May 2026 model, which predates the leak fix: 41%, margins near zero. The real run uses `ende_general_z`)* *(done Nov 11, on 158 triples: CometKiwi 87%, EN-DE model 63%, length baseline 62%; register is CometKiwi's weak spot at 57%)*
- Bonus: score your own Spanish-to-English MT model's outputs on the set's sources and see which categories it falls into
- README rewritten for outsiders: question, data, method, results, limits, with examples per category *(done)*
- Rename `src/evaluate.py` to `src/evaluation.py` (it shadows the Hugging Face `evaluate` package); a few tests (no source in two splits, tokenizer guard, metrics) *(done)*
- LICENSE (MIT code) plus data and model licence notes; make the repo public

**Done when:** 150+ accepted triples are scored, and a public repo's README answers the question with a per-category table and examples, next to the length baseline.

## 4. ES-EN training data and transfer · In progress · round 2 trained (Dec 16, 2026): catches what it was taught
- Machine translations in both directions with opus-mt (CC BY 4.0), three per source so quality spreads from good to bad: beam search, sampling, and beam search on a damaged source *(`src/make_labels.py`, Dec 2026; replaces NLLB-200, whose licence is non-commercial)*. Sources: 15,000 human-translated sentences from Tatoeba, GlobalVoices and Europarl (the MT project's mix-v3), none from the register test set. On this PC's CPU that takes most of a day, so the Helm's Colab job "COMET labels for tqe_comet" (`notebooks/make_labels_colab.ipynb`) runs it on a GPU in about half an hour, checks the labels and saves them to Drive
- Pseudo-labels from COMET-22 (Apache 2.0), which scores each translation against the human reference, instead of CometKiwi (non-commercial) *(done, Dec 14: 40,287 scored translations of 14,992 sources; mean 0.90 for beam, 0.83 sampled, 0.74 damaged; Pearson 0.69 with chrF)*. A model that sees only lengths and casing gets 0.464 test Pearson, so the trained model has to beat that clearly. Spot-check 100 of them yourself: where do you and COMET-22 disagree?
- A commercially licensed model on them for lang-feed, both directions in one: `configs/tqe_comet.yaml` (XLM-R large). Every run also reports its register-test accuracy beside its test correlation *(done, Dec 14: test Pearson 0.872, register test 74%, results in the README)*
- Second round, so it can turn a translation down: 13,262 added examples, untranslated copies, unrelated sentences and good translations with one wrong number, negation or person, scored low, beside pairs with the same change in both languages, scored high *(trained Dec 16, run 20261214-163255-tqe-comet-v2; `src/add_meaning_errors.py`, `configs/tqe_comet_v2.yaml`)*. With a pass mark that lets 95% of good translations through, it stops 99 to 100% of the generated test errors and all untranslated copies. Use round 1 to rank, not to approve
- Round 2 succeeds if it keeps round 1's correlation on the COMET rows (0.872), stops nearly all the hand-written errors of the kinds it trained on (round 1: 7 of 32) and clearly more of the kinds it didn't (round 1: 11 of 48), and doesn't lose ground on the register test (74%) *(result, Dec 16: one of four met. Trained kinds 27 of 32; new kinds 14 of 48; COMET-row correlation 0.824; register test 68%. On the new kinds it scores the wrong version below the right one in most pairs (tense 7 of 8; opposites, roles, missing information and wrong word 8 of 8), but for tense, opposites, roles and wrong words only by 0.03 to 0.09 on average, too little to fall under the pass mark (missing information, 0.23 lower, is caught 6 of 8 times); half-translated text, lower in 3 of 8, is a blind spot)*
- Rules in front of round 1 instead of a round 3 (`src/guards.py`): untranslated, half-translated, wrong numbers, negation. 41 of the 80 hand-written errors stopped (round 1 alone: 18), none of the right translations turned down, 2.6% of good test translations flagged *(done Dec 16)*
- Check the 80 hand-written pairs yourself (`data/meaning/pairs.tsv`, drafted by Claude): is every "right" right and every "wrong" wrong?
- Transfer experiment: the EN-DE model zero-shot on Spanish to English vs fine-tuned on the pseudo-labels, on DA-style scores and on the register set

**Done when:** a transfer table (zero-shot vs fine-tuned), a short note on where the pseudo-labels disagree with a human, and a commercially licensed Spanish-English QE model with its test and register numbers.

## 5. Teach it register · Later
- Contrastive fine-tuning: a margin-ranking loss on triples (cross-validated folds, never the test triples) mixed with the DA regression loss
- Does ranking accuracy rise without hurting correlation with human DA scores?
- Stretch: a word-level OK/BAD head (design notes in `model.py` and `data.py`)

**Done when:** a before/after table on held-out triples and on the DA test set.

## 6. Showcase · Later
- `REPORT.md`: a short paper-style write-up of milestones 1 to 5
- The model on the Hugging Face Hub (CC BY-NC 4.0) with a model card; a Space that scores two translations of one sentence side by side
- GitHub Actions running the tests

**Done when:** a recruiter can read the report, try the demo, and see the code run in CI.

## Decisions
- **Direction:** Spanish to English, so the judge (you) assesses English naturalness.
- **Licences:** code under MIT; the EN-DE models are non-commercial (CC BY-NC 4.0), since the WMT DA data and CometKiwi carry non-commercial terms. The `tqe_comet` model uses only sources that allow commercial use (Tatoeba CC BY 2.0 FR, GlobalVoices CC BY 3.0, Europarl, opus-mt CC BY 4.0, COMET-22 Apache 2.0), so lang-feed can ship it with credit (Dec 2026). Training data is never redistributed.
- **Public:** at the end of milestone 3, with at least **150 accepted triples** (decided Nov 2026); later milestones continue in the open.
- **Where the final scoring runs:** Colab (the z-score EN-DE model and CometKiwi both run there), not on a local copy of the checkpoints.
