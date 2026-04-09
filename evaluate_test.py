"""
evaluate_test.py — Run per-pair BLEU evaluation on the held-out test set.

Usage:
    python evaluate_test.py --checkpoint ./outputs/mbart50-multilingual/checkpoint-best
"""

import sys, os, argparse
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from data.dataset       import load_multilingual_dataset
from model.model        import load_finetuned_model
from evaluation.evaluate import evaluate_on_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Path to fine-tuned model checkpoint directory")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    print("Loading test data …")
    ds = load_multilingual_dataset()

    print(f"Loading model from {args.checkpoint} …")
    tokenizer, model = load_finetuned_model(args.checkpoint)
    model.eval()

    print("\nRunning evaluation …\n")
    results = evaluate_on_test(model, tokenizer, ds["test"],
                               batch_size=args.batch_size)

    print("\n" + "=" * 40)
    print("Per-pair BLEU scores:")
    print(results.to_string(index=False))
    avg = results["bleu"].mean()
    print(f"\nMacro-average BLEU: {avg:.2f}")


if __name__ == "__main__":
    main()
