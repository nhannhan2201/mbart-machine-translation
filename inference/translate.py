"""
inference/translate.py — Translation utilities with Top-p / Top-k sampling.

Three decoding strategies are supported:
  - top_p          : Nucleus sampling (sample from tokens whose cumulative
                     probability >= p).  Adapts to the shape of the distribution.
  - top_k          : Sample from the k highest-probability tokens.
                     Fixed candidate set size regardless of distribution shape.
  - top_p_k        : Apply top-k first, then top-p on the filtered set.
                     Most commonly used in production LLM deployments.
"""

import torch
from config import (
    LANG_TO_MBART, INFERENCE_MAX_LEN,
    TOP_P, TOP_K, TEMPERATURE,
    DEFAULT_SRC_LANG, DEFAULT_TGT_LANG,
)


# ──────────────────────────────────────────────────────────────────────────────
# Core translate function
# ──────────────────────────────────────────────────────────────────────────────

def translate(
    text: str,
    model,
    tokenizer,
    src_lang: str = DEFAULT_SRC_LANG,
    tgt_lang: str = DEFAULT_TGT_LANG,
    strategy: str = "top_p_k",       # "top_p" | "top_k" | "top_p_k" | "greedy"
    top_p: float  = TOP_P,
    top_k: int    = TOP_K,
    temperature: float = TEMPERATURE,
    max_length: int    = INFERENCE_MAX_LEN,
) -> str:
    """
    Translate a single sentence.

    Args:
        text:        Source sentence.
        model:       Fine-tuned mBART model.
        tokenizer:   Matching tokenizer.
        src_lang:    Two-letter source language code, e.g. "en".
        tgt_lang:    Two-letter target language code, e.g. "vi".
        strategy:    Decoding strategy — "top_p", "top_k", "top_p_k", or "greedy".
        top_p:       Nucleus probability threshold (used by top_p / top_p_k).
        top_k:       Candidate vocab size (used by top_k / top_p_k).
        temperature: Sampling temperature (higher = more random).
        max_length:  Maximum output token length.

    Returns:
        Translated string.
    """
    device = next(model.parameters()).device

    tokenizer.src_lang = LANG_TO_MBART[src_lang]
    tokenizer.tgt_lang = LANG_TO_MBART[tgt_lang]
    forced_bos = tokenizer.convert_tokens_to_ids(LANG_TO_MBART[tgt_lang])

    enc = tokenizer(text, return_tensors="pt").to(device)

    gen_kwargs = dict(forced_bos_token_id=forced_bos, max_length=max_length)

    if strategy == "greedy":
        pass  # no extra kwargs needed
    elif strategy == "top_p":
        gen_kwargs.update(do_sample=True, top_p=top_p, temperature=temperature)
    elif strategy == "top_k":
        gen_kwargs.update(do_sample=True, top_k=top_k, temperature=temperature)
    elif strategy == "top_p_k":
        gen_kwargs.update(do_sample=True, top_p=top_p, top_k=top_k, temperature=temperature)
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}. "
                         "Choose from 'greedy', 'top_p', 'top_k', 'top_p_k'.")

    with torch.no_grad():
        output = model.generate(**enc, **gen_kwargs)

    return tokenizer.decode(output[0], skip_special_tokens=True)


# ──────────────────────────────────────────────────────────────────────────────
# Comparison helper
# ──────────────────────────────────────────────────────────────────────────────

def compare_strategies(
    sentences: list[str],
    model,
    tokenizer,
    src_lang: str = DEFAULT_SRC_LANG,
    tgt_lang: str = DEFAULT_TGT_LANG,
) -> list[dict]:
    """
    Translate a list of sentences with all four strategies and return
    a list of dicts (one per sentence) for easy DataFrame display.
    """
    results = []
    strategies = ["greedy", "top_p", "top_k", "top_p_k"]

    for src in sentences:
        row = {"source": src}
        for strat in strategies:
            row[strat] = translate(src, model, tokenizer,
                                   src_lang=src_lang, tgt_lang=tgt_lang,
                                   strategy=strat)
        results.append(row)
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Interactive CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from model.model import load_finetuned_model

    parser = argparse.ArgumentParser(description="Translate text with fine-tuned mBART-50")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to fine-tuned model directory")
    parser.add_argument("--src",  default="en", help="Source language code")
    parser.add_argument("--tgt",  default="vi", help="Target language code")
    parser.add_argument("--strategy", default="top_p_k",
                        choices=["greedy", "top_p", "top_k", "top_p_k"])
    parser.add_argument("--text", nargs="+",
                        help="Sentence(s) to translate (if omitted → interactive)")
    args = parser.parse_args()

    print(f"Loading model from {args.checkpoint} …")
    tokenizer, model = load_finetuned_model(args.checkpoint)
    model.eval()

    if args.text:
        for sentence in args.text:
            result = translate(sentence, model, tokenizer,
                               src_lang=args.src, tgt_lang=args.tgt,
                               strategy=args.strategy)
            print(f"[{args.src}] {sentence}")
            print(f"[{args.tgt}] {result}\n")
    else:
        print(f"Interactive mode ({args.src} → {args.tgt}, strategy={args.strategy}). "
              "Type 'quit' to exit.\n")
        while True:
            text = input("Input: ").strip()
            if text.lower() in ("quit", "exit", "q"):
                break
            if text:
                print("Output:", translate(text, model, tokenizer,
                                           src_lang=args.src, tgt_lang=args.tgt,
                                           strategy=args.strategy))
