# mBART-50 Multilingual Neural Machine Translation

Fine-tune **Facebook's mBART-large-50** on the [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) corpus for three language pairs simultaneously:

| Pair | Direction |
|------|-----------|
| `en-vi` | English → Vietnamese |
| `en-fr` | English → French |
| `de-en` | German → English |

Key features:
- **Balanced cross-entropy loss** — prevents dominant language pairs from over-shadowing smaller ones
- **Top-p / Top-k / Combined sampling** at inference time
- **Per-pair BLEU** evaluation on held-out test set
- Clean modular code — easy to add new language pairs

---

## Project Structure

```
mbart50-nmt/
│
├── config.py              ← All hyperparameters in one place
│
├── data/
│   └── dataset.py         ← Load OPUS-100, tokenise, collate
│
├── model/
│   └── model.py           ← Load tokenizer & mBART-50 model
│
├── training/
│   └── trainer.py         ← BalancedLossSeq2SeqTrainer + metrics
│
├── evaluation/
│   └── evaluate.py        ← Per-pair BLEU on test set
│
├── inference/
│   └── translate.py       ← Translate with greedy/top-p/top-k
│
├── train.py               ← ▶ Main training script
├── evaluate_test.py       ← ▶ Evaluation script
│
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU recommended.** mBART-large-50 has ~680 M parameters.
> Use a machine with at least 16 GB VRAM (A100 / V100) or enable gradient checkpointing.

### 2. Train

```bash
python train.py
```

The best checkpoint (by validation BLEU) is saved to `./outputs/mbart50-multilingual/`.

### 3. Evaluate on the test set

```bash
python evaluate_test.py --checkpoint ./outputs/mbart50-multilingual/<checkpoint-folder>
```

Sample output:
```
  pair  bleu      n
 en-vi  24.50   2000
 en-fr  31.20   2000
 de-en  28.80   2000

Macro-average BLEU: 28.17
```

### 4. Translate from the command line

```bash
# Single sentence
python inference/translate.py \
    --checkpoint ./outputs/mbart50-multilingual/<checkpoint-folder> \
    --src en --tgt vi \
    --strategy top_p_k \
    --text "I love machine learning."

# Interactive mode
python inference/translate.py \
    --checkpoint ./outputs/mbart50-multilingual/<checkpoint-folder> \
    --src en --tgt vi
```

---

## Configuration

All settings live in **`config.py`**:

| Setting | Default | Description |
|---------|---------|-------------|
| `LANG_CONFIGS` | en-vi, en-fr, de-en | Language pairs to train on |
| `MAX_SAMPLES_PER_PAIR` | 50 000 | Training examples per pair |
| `MAX_LEN` | 128 | Max token length |
| `NUM_TRAIN_EPOCHS` | 2 | Training epochs |
| `PER_DEVICE_TRAIN_BATCH` | 8 | Batch size per GPU |
| `TOP_P` | 0.9 | Nucleus sampling p |
| `TOP_K` | 50 | Top-k candidate size |
| `TEMPERATURE` | 0.7 | Sampling temperature |

### Adding a new language pair

1. Open `config.py`
2. Add your pair to `LANG_CONFIGS`, e.g. `("en-zh", "en", "zh")`
3. Add the mBART token to `LANG_TO_MBART`, e.g. `"zh": "zh_CN"`
4. Re-run `python train.py`

---

## Decoding Strategies

| Strategy | Description | Best for |
|----------|-------------|----------|
| `greedy` | Always pick highest probability token | Deterministic output / BLEU eval |
| `top_p` | Sample from tokens with cumulative prob ≥ p | Natural, diverse translations |
| `top_k` | Sample from top-k tokens only | Controlled diversity |
| `top_p_k` | Apply top-k then top-p | Best of both worlds (recommended) |

---

## Training Details

- **Model**: `facebook/mbart-large-50-many-to-many-mmt` (680 M params)
- **Dataset**: OPUS-100 (up to 50 k examples / pair)
- **Balanced loss**: per-sample weight = `√(total / pair_count)`
- **Evaluation**: SacreBLEU corpus BLEU on validation set after each epoch
- **Checkpoint**: best model by validation BLEU is kept

---

## References

- Liu et al. (2020) — [Multilingual Denoising Pre-training for NMT (mBART)](https://arxiv.org/abs/2001.08210)
- Tang et al. (2021) — [Multilingual Translation with Extensible Multilingual Pretraining (mBART-50)](https://arxiv.org/abs/2008.00401)
- [OPUS-100 Dataset](https://huggingface.co/datasets/Helsinki-NLP/opus-100)
