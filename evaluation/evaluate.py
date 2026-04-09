"""
evaluation/evaluate.py — Per-pair BLEU evaluation on the test set.
"""

import torch
import evaluate
import pandas as pd
from tqdm import tqdm

from config import LANG_TO_MBART, INFERENCE_MAX_LEN


sacrebleu = evaluate.load("sacrebleu")


def evaluate_on_test(model, tokenizer, test_ds, batch_size: int = 16) -> pd.DataFrame:
    """
    Run greedy decoding on every sample in test_ds and compute BLEU
    per language pair.  Returns a DataFrame with one row per pair.
    """
    model.eval()
    device = next(model.parameters()).device

    # Group indices by language pair
    pair_indices: dict[str, list[int]] = {}
    for i, pair in enumerate(test_ds["pair"]):
        pair_indices.setdefault(pair, []).append(i)

    rows = []
    for pair, indices in pair_indices.items():
        src_lang, tgt_lang = pair.split("-")
        tokenizer.src_lang = LANG_TO_MBART[src_lang]
        forced_bos = tokenizer.convert_tokens_to_ids(LANG_TO_MBART[tgt_lang])

        preds, refs = [], []

        for start in tqdm(range(0, len(indices), batch_size),
                          desc=f"Evaluating {pair}", leave=False):
            batch_idx = indices[start: start + batch_size]
            srcs = [test_ds[i]["src"] for i in batch_idx]
            tgts = [test_ds[i]["tgt"] for i in batch_idx]

            enc = tokenizer(
                srcs, return_tensors="pt",
                padding=True, truncation=True, max_length=INFERENCE_MAX_LEN
            ).to(device)

            with torch.no_grad():
                out = model.generate(
                    **enc,
                    forced_bos_token_id=forced_bos,
                    max_length=INFERENCE_MAX_LEN,
                )

            decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
            preds.extend([d.strip() for d in decoded])
            refs.extend([[t.strip()] for t in tgts])

        result = sacrebleu.compute(predictions=preds, references=refs)
        rows.append({"pair": pair, "bleu": round(result["score"], 2), "n": len(indices)})
        print(f"  {pair}: BLEU = {result['score']:.2f}  (n={len(indices)})")

    return pd.DataFrame(rows)
