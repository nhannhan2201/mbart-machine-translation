"""
train.py — Main training script.

Usage:
    python train.py

This script:
  1. Loads the OPUS-100 multilingual dataset (en-vi, en-fr, de-en)
  2. Tokenises with the mBART-50 tokenizer
  3. Computes per-pair balance weights
  4. Fine-tunes mBART-large-50 with balanced cross-entropy loss
  5. Saves the best checkpoint to ./outputs/mbart50-multilingual/
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from data.dataset    import load_multilingual_dataset, preprocess_dataset, \
                            collate_fn, compute_pair_weights
from model.model     import load_tokenizer, load_model
from training.trainer import build_trainer


def main():
    print("=" * 60)
    print("  mBART-50 Multilingual NMT — Fine-tuning")
    print("=" * 60)

    # 1. Load raw data
    print("\n[1/4] Loading OPUS-100 dataset …")
    ds = load_multilingual_dataset()
    print(f"      Train: {len(ds['train'])} | "
          f"Val: {len(ds['validation'])} | "
          f"Test: {len(ds['test'])}")

    # 2. Load tokenizer & model
    print("\n[2/4] Loading tokenizer and model …")
    tokenizer = load_tokenizer()
    model     = load_model()
    print(f"      Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 3. Preprocess (tokenise)
    print("\n[3/4] Tokenising dataset …")
    preprocessed = preprocess_dataset(ds, tokenizer)

    # Compute balanced-loss weights
    pair_weights = compute_pair_weights(preprocessed["train"])
    print(f"      Pair weights: {pair_weights}")

    # 4. Train
    print("\n[4/4] Training …")
    trainer = build_trainer(
        model=model,
        tokenizer=tokenizer,
        train_ds=preprocessed["train"],
        eval_ds=preprocessed["validation"],
        collate_fn=collate_fn,
        pair_weights=pair_weights,
    )
    trainer.train()

    print("\n✅  Training complete.  Best checkpoint saved to:", trainer.args.output_dir)


if __name__ == "__main__":
    main()
