"""
model.py — XLM-RoBERTa with a sentence-level regression head for TQE.

Architecture:
  XLMRobertaModel → [CLS] pooled → Dropout(0.1) → Linear(hidden_size, 1)

Output is a raw scalar (no sigmoid/activation). Training uses MSE against
normalized DA scores in [0, 1], so predictions will naturally land in that range
for in-distribution inputs but are not mathematically bounded.
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer, XLMRobertaModel, XLMRobertaConfig, PreTrainedModel

META_FILE = "tqe_meta.json"  # written next to best_model by train.py: how its data was built


class TQEModel(PreTrainedModel):
    """
    Sentence-level quality estimation regressor on top of XLM-RoBERTa.

    Inherits PreTrainedModel so that .from_pretrained() / .save_pretrained()
    work out of the box with HuggingFace Trainer.
    """

    config_class = XLMRobertaConfig

    def __init__(self, config: XLMRobertaConfig, dropout: float = 0.1):
        super().__init__(config)
        self.xlm_roberta = XLMRobertaModel(config, add_pooling_layer=True)
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Linear(config.hidden_size, 1)

        # TODO (word-level QE): Add a token-level classification head here.
        #   Suggested approach:
        #     self.token_classifier = nn.Linear(config.hidden_size, 2)  # OK / BAD
        #   At forward time, apply it to the MT token span of last_hidden_state
        #   (not the full sequence — src tokens should be excluded from loss).
        #   Requires knowing the MT span boundaries per example; see data.py
        #   DESIGN NOTE in preprocess() for how to expose those offsets.
        #   Loss will be a weighted sum: alpha * mse_loss + (1-alpha) * ce_loss.

        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs,
    ) -> dict:
        outputs = self.xlm_roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        # pooler_output is the [CLS] token passed through a tanh-activated linear layer.
        # This is standard for sentence-level tasks; swap to mean pooling if ablating.
        pooled = self.dropout(outputs.pooler_output)
        logits = self.regressor(pooled).squeeze(-1)  # shape: (batch,)

        loss = None
        if labels is not None:
            loss = nn.functional.mse_loss(logits, labels.float())

        return {"loss": loss, "logits": logits}

    @classmethod
    def from_xlmr_pretrained(cls, model_name: str = "xlm-roberta-base", dropout: float = 0.1):
        """
        Convenience constructor: loads XLM-R weights and wraps with regression head.

        The regressor Linear layer is randomly initialized; only the XLM-R backbone
        carries pretrained weights.
        """
        config = XLMRobertaConfig.from_pretrained(model_name)
        model = cls(config, dropout=dropout)
        # Load backbone weights, ignoring the regression head (not present in base checkpoint).
        xlmr_state = XLMRobertaModel.from_pretrained(model_name).state_dict()
        missing, unexpected = model.xlm_roberta.load_state_dict(xlmr_state, strict=True)
        if missing or unexpected:
            raise RuntimeError(
                f"Backbone weight mismatch — missing: {missing}, unexpected: {unexpected}"
            )
        return model


def load_tokenizer(checkpoint: str, fallback: str = "xlm-roberta-base"):
    """The checkpoint's own tokenizer when it saved one, otherwise the base model's.

    Check for the files rather than catching an error: transformers 5 no longer raises when a folder
    has no tokenizer files. It quietly builds an empty tokenizer that turns every word into <unk>,
    which is what made the first EN-DE model score Pearson 0.0017 in evaluation.py (then evaluate.py) instead of 0.236.
    """
    has_files = any((Path(checkpoint) / f).exists() for f in ("tokenizer.json", "sentencepiece.bpe.model"))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint if has_files else fallback)
    if len(tokenizer) < 1000:
        raise RuntimeError(f"Tokenizer from {checkpoint if has_files else fallback} has only {len(tokenizer)} "
                           "entries; it would turn every word into <unk>.")
    return tokenizer


def load_meta(checkpoint: str) -> dict:
    """How the checkpoint's training data was built (label, split_by, lang_pair, domain), so
    evaluation rebuilds the same test split. Checkpoints from before tqe_meta.json used raw
    labels and a row-level split."""
    path = Path(checkpoint) / META_FILE
    return json.loads(path.read_text()) if path.exists() else {"label": "raw", "split_by": "row"}
