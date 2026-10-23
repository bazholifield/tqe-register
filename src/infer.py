"""
infer.py — Single-pair inference for any language pair XLM-R supports.

Usage:
  python src/infer.py \\
      --src "The cat sat on the mat." \\
      --mt "Die Katze saß auf der Matte." \\
      --checkpoint checkpoints/ende_general/best_model \\
      --domain general

Output: predicted quality score (float, normalized to approx [0, 1]).

Language-agnostic: works for any source-target pair the loaded checkpoint has
seen during training, or can plausibly generalize to via XLM-R's multilingual
representations.
"""

import argparse
import logging
import sys
from functools import lru_cache
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from model import TQEModel, load_tokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _load(checkpoint: str, device: torch.device):
    """Load once per checkpoint, so scoring many pairs from Python doesn't reload 1.1 GB each time."""
    return TQEModel.from_pretrained(checkpoint).to(device).eval(), load_tokenizer(checkpoint)


def predict(
    src: str,
    mt: str,
    checkpoint: str,
    max_length: int = 256,
    device: torch.device | None = None,
) -> float:
    """
    Returns a single quality score for the (src, mt) pair.

    Score is in approximately [0, 1] for in-distribution inputs (where 1 = perfect).
    Out-of-distribution inputs may produce scores outside this range — this is
    expected behavior since there is no sigmoid/clamp on the output.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer = _load(checkpoint, device)

    encoded = tokenizer(
        src,
        mt,
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**encoded)

    score = outputs["logits"].squeeze().item()
    return score


def main():
    parser = argparse.ArgumentParser(description="TQE single-pair inference.")
    parser.add_argument("--src", required=True, help="Source sentence")
    parser.add_argument("--mt", required=True, help="Machine translation output")
    parser.add_argument("--checkpoint", required=True, help="Path to saved model directory")
    parser.add_argument(
        "--domain", default=None,
        help="Domain hint (general | edtech). Informational only — does not change inference."
    )
    parser.add_argument("--max_length", type=int, default=256)
    args = parser.parse_args()

    score = predict(
        src=args.src,
        mt=args.mt,
        checkpoint=args.checkpoint,
        max_length=args.max_length,
    )

    domain_tag = f" [{args.domain}]" if args.domain else ""
    print(f"Quality score{domain_tag}: {score:.4f}")


if __name__ == "__main__":
    main()
