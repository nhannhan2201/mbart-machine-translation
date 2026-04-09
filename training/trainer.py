"""
training/trainer.py — Custom Seq2Seq Trainer with balanced cross-entropy loss.

Why Balanced Loss?
  When training on multiple language pairs of different sizes, the dominant
  pair would otherwise dominate the gradient signal.  We apply a per-sample
  weight (inverse-frequency, sqrt-smoothed) so every language pair
  contributes equally to parameter updates.
"""

import os
import torch
import numpy as np
import evaluate
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

from config import (
    OUTPUT_DIR, PER_DEVICE_TRAIN_BATCH, PER_DEVICE_EVAL_BATCH,
    NUM_TRAIN_EPOCHS, LOGGING_STEPS, SAVE_TOTAL_LIMIT, LOAD_BEST_MODEL_AT_END
)


# ──────────────────────────────────────────────────────────────────────────────
# Balanced-loss trainer
# ──────────────────────────────────────────────────────────────────────────────

class BalancedLossSeq2SeqTrainer(Seq2SeqTrainer):
    """
    Subclass of Seq2SeqTrainer that weights the loss of each sample by the
    inverse frequency of its language pair.
    """

    def __init__(self, pair_weights: dict = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pair_weights = pair_weights or {}

    # Strip non-tensor 'pair' column before prediction so the parent's
    # generate() call doesn't receive unexpected kwargs.
    def prediction_step(self, model, inputs, prediction_loss_only=None,
                        ignore_keys=None, **gen_kwargs):
        inputs = {k: v for k, v in inputs.items() if k != "pair"}
        return super().prediction_step(
            model, inputs, prediction_loss_only, ignore_keys, **gen_kwargs
        )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if "pair" not in inputs:
            # Fallback to standard loss (e.g., during prediction)
            return super().compute_loss(model, inputs,
                                        return_outputs=return_outputs, **kwargs)

        pairs   = inputs.pop("pair")           # list[str], len = batch_size
        outputs = model(**inputs)
        logits  = outputs.logits               # (B, T, V)
        labels  = inputs["labels"]             # (B, T)

        # Per-token cross-entropy (no averaging yet)
        loss_fct       = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
        loss_per_token = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        loss_per_token = loss_per_token.view(labels.size(0), -1)   # (B, T)

        # Average over non-padding tokens → per-sample loss
        mask           = (labels != -100).float()
        loss_per_sample = (loss_per_token * mask).sum(1) / mask.sum(1).clamp(min=1)

        # Apply language-pair weights
        weights = torch.tensor(
            [self.pair_weights.get(p, 1.0) for p in pairs],
            device=loss_per_sample.device,
            dtype=loss_per_sample.dtype,
        )
        loss = (loss_per_sample * weights).mean()

        return (loss, outputs) if return_outputs else loss


# ──────────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────────

def build_compute_metrics(tokenizer):
    """Return a compute_metrics function that calculates corpus BLEU."""
    metric = evaluate.load("sacrebleu")

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]

        preds  = np.where(preds  != -100, preds,  tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        decoded_preds  = tokenizer.batch_decode(
            preds, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        decoded_labels = tokenizer.batch_decode(
            labels, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )

        decoded_preds  = [p.strip() for p in decoded_preds]
        decoded_labels = [[l.strip()] for l in decoded_labels]

        result = metric.compute(predictions=decoded_preds, references=decoded_labels)
        return {"bleu": result["score"]}

    return compute_metrics


# ──────────────────────────────────────────────────────────────────────────────
# Training entry-point
# ──────────────────────────────────────────────────────────────────────────────

def build_trainer(model, tokenizer, train_ds, eval_ds, collate_fn, pair_weights):
    """Assemble and return a ready-to-call trainer."""
    os.environ["WANDB_DISABLED"] = "true"

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        logging_steps=LOGGING_STEPS,
        predict_with_generate=True,
        remove_unused_columns=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH,
        save_total_limit=SAVE_TOTAL_LIMIT,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        load_best_model_at_end=LOAD_BEST_MODEL_AT_END,
        report_to="none",
    )

    trainer = BalancedLossSeq2SeqTrainer(
        pair_weights=pair_weights,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collate_fn,
        processing_class=tokenizer,
        compute_metrics=build_compute_metrics(tokenizer),
    )
    return trainer
