# Roadmap

**The question:** do translation quality-estimation (QE) models notice when a translation is
correct but unnatural (a calque, the wrong register, textbook word order)? Standard QE
benchmarks score meaning; a language learner needs to know whether a fluent speaker would say
it that way. This project builds the test for that, measures how existing approaches do, and
tries to teach a model the difference.

Each milestone ends with exit criteria. The register test set (Milestone 2) is the centrepiece.
The direction is **Spanish → English**: I judge whether the English sounds natural, and the
errors are the ones Spanish speakers' English (and Spanish→English MT) actually makes. The repo
goes public at the end of Milestone 3, once there's a result worth showing; later milestones add
to it in the open.

Licences: code under MIT, models non-commercial (CC BY-NC 4.0), because the EN-DE training data
and NLLB/CometKiwi carry non-commercial terms. Training data is never redistributed.

## Done so far

- [x] Project skeleton, data pipeline, XLM-RoBERTa regression model, Trainer loop with Pearson/Spearman/MAE
- [x] Contrastive register evaluation protocol (`evaluate.py --contrastive_set`)
- [x] First EN-DE run (May 2026, Colab): test Pearson 0.236 / Spearman 0.189, on a split that turned out to leak (below)
- [x] Found why `evaluate.py` reported 0.0017 for that model: transformers 5 builds an empty tokenizer instead of raising when a checkpoint has none. Fixed (`model.load_tokenizer`), and `train.py` now re-checks predictions after saving
- [x] Found a split leak: 13,572 rows but only 1,002 source sentences, so every test source was also in training. Added `split_by: source`
- [x] z-score labels as an option, dynamic padding (faster training), pinned library versions for local and Colab

## Milestone 1: an honest EN-DE baseline

- [x] Train `ende_general` (raw labels) and `ende_general_z` (z-scores) on the source-grouped split: test Pearson 0.204 vs 0.317
- [x] Results table: row vs source split (how much the leak inflated the score), raw vs z labels (in README)
- [ ] Put the numbers in context with published WMT21 QE results for EN-DE (cited, not reproduced)
- [ ] Optional: more EN-DE training data from other WMT years, keeping source sentences disjoint across splits
- [ ] Optional ablations: mean pooling vs the `[CLS]` pooler; `xlm-roberta-large` if it fits on a T4

**Exit criteria**
- A baseline you can defend in an interview: the split is justified, the numbers reproduce from a clean clone.

## Milestone 2: the register test set (ES→EN)

- [x] `ANNOTATION.md`: what counts as a naturalness/register error vs a meaning (adequacy) error, with categories and examples:
  calques (*make a question*), false friends (*actually* for *actualmente*), article overuse (*the life is hard*),
  dropped or extra subjects (*is raining*), prepositions (*depend of*, *married with*), tense and aspect
  (*since two years*), word order, and register (*usted* rendered as stiff, formal English)
- [ ] 150–300 triples (Spanish source, natural English, correct-but-unnatural English). Claude drafts candidates from Tatoeba; you write, fix and judge every one (first 48 drafted in `data/register/candidates.tsv`, unreviewed)
- [ ] Optional: a second annotator on 50 triples, and agreement (Cohen's kappa)

**Exit criteria**
- A test set you'd defend line by line, with every triple's category and a one-line reason.

## Milestone 3: do QE models notice? (then go public)

- [ ] Ranking accuracy per category for the EN-DE model (zero-shot on ES→EN) and CometKiwi as a strong reference (Colab; accept CometKiwi's licence on Hugging Face first)
- [ ] Bonus: score your own ES→EN MT model's outputs on the set's sources, and see which categories it falls into
- [ ] README rewritten for outsiders: question → data → method → results → limits, with examples per category
- [ ] Rename `src/evaluate.py` → `src/evaluation.py` (it shadows the Hugging Face `evaluate` package); a few tests (no source in two splits, tokenizer guard, metrics)
- [ ] LICENSE (MIT code) plus data/model licence notes; **make the repo public**. History is a handful of commits with no secrets or data; fine as is, or squash into one "initial public release" (your call)

**Exit criteria**
- A public repo whose README answers the question with a per-category table and examples.

## Milestone 4: ES-EN training data and transfer

- [ ] Machine translations of Tatoeba's Spanish sentences into English with NLLB-200 (distilled 600M) on Colab
- [ ] Pseudo-labels from CometKiwi
- [ ] Spot-check 100 pseudo-labels yourself: how often do you agree with CometKiwi, and where not?
- [ ] Transfer experiment: the EN-DE model zero-shot on ES→EN vs fine-tuned on the pseudo-labels, on DA-style scores and on the register set

**Exit criteria**
- A transfer table (zero-shot vs fine-tuned) and a short note on where the pseudo-labels disagree with a human.

## Milestone 5: teach it register

- [ ] Contrastive fine-tuning: a margin-ranking loss on triples (cross-validated folds, never the test triples) mixed with the DA regression loss
- [ ] Does ranking accuracy rise without hurting correlation with human DA scores?
- [ ] Stretch: word-level OK/BAD head (design notes in `model.py` and `data.py`)

**Exit criteria**
- A before/after table on held-out triples and on the DA test set.

## Milestone 6: showcase

- [ ] `REPORT.md`: a short paper-style write-up of Milestones 1–5
- [ ] Model on the Hugging Face Hub (CC BY-NC 4.0) with a model card; a Space demo that scores two translations of one sentence side by side
- [ ] GitHub Actions running the tests
