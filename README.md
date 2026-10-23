# Translation Quality Estimation

Reference-free quality estimation for machine translation: 

Given a source sentence and an MT output, predict how good the translation is. No reference translation
needed for inference.

## The actual problem I'm trying to solve

Most QE research benchmarks against news MT. Most annotators aim just to preserve the original meaning. It's not the same question a language
learner needs answered, which is closer to: "would a fluent speaker say it this way?"

A translation can be useful and still teach a learner bad habits like
unnatural word order, calque phrasing, or an excessively formal register.
An annotator who speaks the target language
fluently might score an overly literal translation 85/100 because nothing is actually wrong, just
slightly off. That's a problem if the output is going into a language learning app.

This project has two angles:

1. **Cross-lingual transfer**: train on EN-DE (WMT21 DA scores, news domain),
   evaluate on EN-ES. Does the transfer work well?
2. **Domain adaptation**: general news MT quality vs. EdTech / language learning content.
   Does a model trained on news DA scores penalize unnatural register, and if not, can we fix that with a small contrastive evaluation set?

The second question is the more interesting one. My plan is to build a contrastive
evaluation set of (source, fluent translation, technically-correct-but-unnatural translation)
triples and measure whether or not the model ranks them right. Standard benchmarks don't
measure this well.

## Architecture

XLM-RoBERTa base with a regression head on top of the `[CLS]` token:

```
[CLS] source sentence [SEP] machine translation [SEP]
         ↓ XLM-RoBERTa encoder
         ↓ [CLS] pooler output
         ↓ Dropout(0.1)
         ↓ Linear(768, 1)
         quality score (float)
```

Instead of sigmoid, using raw regression output, MSE loss against normalized DA scores.
Training metric: Pearson r on validation set. Word-level OK/BAD labels are on the roadmap.

## Project structure

```
src/
  data.py       data loading and tokenization
  model.py      XLM-RoBERTa regression head
  train.py      HuggingFace Trainer loop
  evaluate.py   standard + contrastive register evaluation
  infer.py      single-pair inference
configs/
  ende_general.yaml   EN-DE WMT21 training run
  enes_edtech.yaml    EN-ES EdTech fine-tuning run
data/
  raw/          source data (not committed)
  processed/    cached HuggingFace datasets
checkpoints/    saved model checkpoints
results/        eval outputs, W&B logs
```

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10+. Training runs on a single GPU; the model is XLM-RoBERTa base so
it fits comfortably on a 16GB card with batch size 32. On a machine without a GPU, install the CPU
build of PyTorch first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`);
evaluation and inference run fine on CPU.

Two config keys decide how the data is built, and are saved with the model (`tqe_meta.json`) so
`evaluate.py` rebuilds the same test split:

- `label`: `raw` (DA scores 0–100, scaled to 0–1) or `z` (z-scores, each annotator standardised)
- `split_by`: `source` (every translation of a source sentence in one split) or `row` (the original split)

## Usage

**Train EN-DE general domain:**
```bash
python src/train.py --config configs/ende_general.yaml
```

**Fine-tune EN-ES EdTech (from EN-DE checkpoint):**
```bash
python src/train.py --config configs/enes_edtech.yaml
```

**Evaluate on test set:**
```bash
python src/evaluate.py \
    --checkpoint checkpoints/ende_general/best_model \
    --lang_pair en-de --domain general
```

**Contrastive register evaluation:**
```bash
python src/evaluate.py \
    --checkpoint checkpoints/enes_edtech/best_model \
    --lang_pair en-es --domain edtech \
    --contrastive_set data/raw/enes_contrastive.tsv
```

**Single-pair inference:**
```bash
python src/infer.py \
    --src "The cat sat on the mat." \
    --mt "Die Katze saß auf der Matte." \
    --checkpoint checkpoints/ende_general/best_model
```

## Data

**EN-DE general**: [WMT21 DA Human Evaluation](https://huggingface.co/datasets/RicardoRei/wmt-da-human-evaluation)
(`RicardoRei/wmt-da-human-evaluation`, filtered to `lp=en-de, year=2021`).
Loaded automatically from the HuggingFace hub.

**EN-ES EdTech**: [Tatoeba EN-ES](https://huggingface.co/datasets/Helsinki-NLP/tatoeba_mt)
as a register proxy — short, pedagogical sentences typical of language learning content.
**Status: placeholder.** The Tatoeba reference translations are standing in for MT output
while I set up the NLLB generation pipeline. Quality scores are also placeholder (CometKiwi
pseudo-labeling is next). See the TODOs in `src/data.py` for the exact pipeline steps.

## Current status

EN-DE baseline (WMT21 DA, October 2026), tested on 1,358 pairs whose source sentences never
appear in training:

| Labels | Test Pearson r | Test Spearman ρ |
|---|---|---|
| Raw DA scores (0–100) | 0.204 | 0.215 |
| **z-scores** | **0.317** | **0.231** |

z-scores (each annotator's scores standardised) are clearly the better training target. The first
run (May 2026) used a row-level split that put every test sentence's source in training too and
scored 0.236 / 0.189, so the leak inflated less than feared. The plan from here is in
[ROADMAP.md](ROADMAP.md).

## W&B logging

Set `use_wandb: true` in the config YAML. If W&B isn't configured the trainer
falls back to no logging without crashing.
