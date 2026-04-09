"""
config.py — Central configuration for mBART-50 Multilingual NMT project.
Edit this file to change model, data, and training settings.
"""

# ─── Model ────────────────────────────────────────────────────────────────────
MODEL_NAME = "facebook/mbart-large-50-many-to-many-mmt"

# ─── Language pairs ───────────────────────────────────────────────────────────
# Format: (opus_config, src_lang_code, tgt_lang_code)
LANG_CONFIGS = [
    ("en-vi", "en", "vi"),
    ("en-fr", "en", "fr"),
    ("de-en", "de", "en"),
]

# mBART-50 language token map
LANG_TO_MBART = {
    "en": "en_XX",
    "vi": "vi_VN",
    "fr": "fr_XX",
    "de": "de_DE",
}

# ─── Data ─────────────────────────────────────────────────────────────────────
MAX_SAMPLES_PER_PAIR = 50_000   # training examples per language pair
MAX_EVAL_SAMPLES     = 1_000    # validation examples per pair
MAX_TEST_SAMPLES     = 2_000    # test examples per pair
MAX_LEN              = 128      # max token length for encoder & decoder

# ─── Training ─────────────────────────────────────────────────────────────────
OUTPUT_DIR               = "./outputs/mbart50-multilingual"
PER_DEVICE_TRAIN_BATCH   = 8
PER_DEVICE_EVAL_BATCH    = 8
NUM_TRAIN_EPOCHS         = 2
LOGGING_STEPS            = 500
SAVE_TOTAL_LIMIT         = 1
LOAD_BEST_MODEL_AT_END   = True

# ─── Inference ────────────────────────────────────────────────────────────────
DEFAULT_SRC_LANG   = "en"
DEFAULT_TGT_LANG   = "vi"
INFERENCE_MAX_LEN  = 128
TOP_P              = 0.9
TOP_K              = 50
TEMPERATURE        = 0.7
