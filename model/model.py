"""
model/model.py — Load the mBART-50 tokenizer and seq2seq model.
"""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from config import MODEL_NAME


def load_tokenizer():
    """Load the mBART-50 tokenizer (SentencePiece-based, use_fast=False)."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    return tokenizer


def load_model():
    """Load the pre-trained mBART-large-50-many-to-many model."""
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    return model


def load_finetuned_model(checkpoint_dir: str):
    """Load a fine-tuned model + tokenizer from a local checkpoint directory."""
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, use_fast=False)
    model     = AutoModelForSeq2SeqLM.from_pretrained(checkpoint_dir)
    return tokenizer, model
