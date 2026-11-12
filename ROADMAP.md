# Roadmap

**Goal:** find out whether translation quality-estimation (QE) models notice when a translation is correct but unnatural (a calque, the wrong register, word-for-word phrasing), build the test that measures it, and try to teach a model the difference.

**Now:** milestone 3's result is in the README: CometKiwi prefers the natural version 87% of the time (86% where length can't help) but is near chance on register (57%), and the EN-DE baseline is at chance on grammatical-but-unnatural items. Next: going public, then teaching a model register (milestones 4 to 5).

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

## 4. ES-EN training data and transfer · Later
- Machine translations of Tatoeba's Spanish sentences into English with NLLB-200 (distilled 600M) on Colab
- Pseudo-labels from CometKiwi; spot-check 100 of them yourself (where do you and CometKiwi disagree?)
- Transfer experiment: the EN-DE model zero-shot on Spanish to English vs fine-tuned on the pseudo-labels, on DA-style scores and on the register set

**Done when:** a transfer table (zero-shot vs fine-tuned) and a short note on where the pseudo-labels disagree with a human.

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
- **Licences:** code under MIT; models non-commercial (CC BY-NC 4.0), since the EN-DE training data and NLLB/CometKiwi carry non-commercial terms. Training data is never redistributed.
- **Public:** at the end of milestone 3, with at least **150 accepted triples** (decided Nov 2026); later milestones continue in the open.
- **Where the final scoring runs:** Colab (the z-score EN-DE model and CometKiwi both run there), not on a local copy of the checkpoints.
