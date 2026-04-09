"""
data/dataset.py — Load and preprocess the OPUS-100 multilingual dataset.
"""

from collections import Counter
from datasets import load_dataset, concatenate_datasets, DatasetDict
import torch

from config import (
    LANG_CONFIGS, LANG_TO_MBART,
    MAX_SAMPLES_PER_PAIR, MAX_EVAL_SAMPLES, MAX_TEST_SAMPLES, MAX_LEN
)


# ──────────────────────────────────────────────────────────────────────────────
# 1. Raw data loading
# ──────────────────────────────────────────────────────────────────────────────

def load_multilingual_dataset() -> DatasetDict:
    """
    Download OPUS-100 for each language pair and merge into a single
    DatasetDict with columns: pair, src, tgt.
    """
    all_train, all_val, all_test = [], [], []

    for config, src, tgt in LANG_CONFIGS:
        pair = f"{src}-{tgt}"
        print(f"  Loading {pair} …")
        ds = load_dataset("Helsinki-NLP/opus-100", config)

        train = ds["train"].select(range(min(len(ds["train"]), MAX_SAMPLES_PER_PAIR)))
        val   = ds["validation"] if "validation" in ds \
                else ds["test"].select(range(MAX_EVAL_SAMPLES))
        test  = ds["test"].select(range(min(len(ds["test"]), MAX_TEST_SAMPLES)))

        def _rename(x, src=src, tgt=tgt, pair=pair):
            return {
                "pair": pair,
                "src":  x["translation"][src],
                "tgt":  x["translation"][tgt],
            }

        train = train.map(_rename, remove_columns=["translation"])
        val   = val.map(_rename,   remove_columns=["translation"])
        test  = test.map(_rename,  remove_columns=["translation"])

        all_train.append(train)
        all_val.append(val)
        all_test.append(test)

    return DatasetDict({
        "train":      concatenate_datasets(all_train),
        "validation": concatenate_datasets(all_val),
        "test":       concatenate_datasets(all_test),
    })


# ──────────────────────────────────────────────────────────────────────────────
# 2. Tokenisation
# ──────────────────────────────────────────────────────────────────────────────

def get_preprocess_fn(tokenizer):
    """
    Return a batched map function that tokenises src→tgt for each sample,
    setting the correct mBART src/tgt language tokens per language pair.
    """
    def preprocess_function(examples):
        input_ids_list, attention_mask_list, labels_list, pair_list = [], [], [], []

        for src, tgt, pair in zip(examples["src"], examples["tgt"], examples["pair"]):
            src_lang, tgt_lang = pair.split("-")
            tokenizer.src_lang = LANG_TO_MBART[src_lang]
            tokenizer.tgt_lang = LANG_TO_MBART[tgt_lang]

            enc = tokenizer(src, padding="max_length", truncation=True, max_length=MAX_LEN)
            dec = tokenizer(tgt, padding="max_length", truncation=True, max_length=MAX_LEN)

            # Replace pad tokens in labels with -100 (ignored by CrossEntropyLoss)
            labels = [-100 if t == tokenizer.pad_token_id else t
                      for t in dec["input_ids"]]

            input_ids_list.append(enc["input_ids"])
            attention_mask_list.append(enc["attention_mask"])
            labels_list.append(labels)
            pair_list.append(pair)

        return {
            "input_ids":      input_ids_list,
            "attention_mask": attention_mask_list,
            "labels":         labels_list,
            "pair":           pair_list,
        }

    return preprocess_function


def preprocess_dataset(ds: DatasetDict, tokenizer) -> DatasetDict:
    fn = get_preprocess_fn(tokenizer)
    return ds.map(fn, batched=True, load_from_cache_file=False)


# ──────────────────────────────────────────────────────────────────────────────
# 3. Collator
# ──────────────────────────────────────────────────────────────────────────────

def collate_fn(examples):
    """
    Custom collator that keeps the 'pair' string column alongside tensors.
    Needed so BalancedLossTrainer can access language-pair weights at
    compute_loss time.
    """
    batch = {
        "input_ids":      torch.tensor([e["input_ids"]      for e in examples]),
        "attention_mask": torch.tensor([e["attention_mask"] for e in examples]),
        "labels":         torch.tensor([e["labels"]         for e in examples]),
    }
    if examples and "pair" in examples[0]:
        batch["pair"] = [e["pair"] for e in examples]
    return batch


# ──────────────────────────────────────────────────────────────────────────────
# 4. Class balance weights
# ──────────────────────────────────────────────────────────────────────────────

def compute_pair_weights(dataset) -> dict:
    """
    Compute inverse-frequency weights (sqrt-smoothed) per language pair.
    Pairs with fewer samples get a higher weight so the model doesn't
    overfit to the dominant pair.
    """
    import math
    counts = Counter(dataset["pair"])
    total  = len(dataset)
    weights = {p: math.sqrt(total / c) for p, c in counts.items()}
    return weights
