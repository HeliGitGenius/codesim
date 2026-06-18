"""
config.py
=========
Single source of truth for paths, model choice, and tunable parameters.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
CODEBASE_DIR: Path = DATA_DIR / "codebase"        # drop Python repos here
MODELS_DIR: Path = ROOT_DIR / "models"            # cached embeddings
INDEX_DIR: Path = ROOT_DIR / "faiss_index"        # FAISS index + id map

EXTRACTED_JSON: Path = DATA_DIR / "extracted_functions.json"
EMBEDDINGS_NPY: Path = MODELS_DIR / "embeddings.npy"
METADATA_JSON: Path = MODELS_DIR / "metadata.json"
INDEX_FILE: Path = INDEX_DIR / "codesim.index"
ID_MAP_JSON: Path = INDEX_DIR / "id_to_metadata.json"

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
# Default is CodeBERT (matches the GitHub Copilot / Code|AI lineage). Override
# with the CODESIM_MODEL env var.
#
# HONEST NOTE: codebert-base was trained with masked language modeling, NOT a
# retrieval/contrastive objective, so raw mean-pooled embeddings are only OK for
# NL->code search. For noticeably better retrieval quality, swap in a model
# actually tuned for code search, e.g.:
#   - "microsoft/unixcoder-base"                              (code understanding)
#   - "flax-sentence-embeddings/st-codesearch-distilroberta-base" (bi-encoder)
#   - "sentence-transformers/all-MiniLM-L6-v2"                (general, 384-dim, fast)
# The whole pipeline below works unchanged with any of these.
MODEL_NAME: str = os.getenv("CODESIM_MODEL", "microsoft/codebert-base")

# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
MAX_FUNC_LINES: int = 50      # truncate function bodies longer than this
MAX_FILE_LINES: int = 1000    # skip files larger than this
SKIP_DIRS: set[str] = {
    "__pycache__", ".git", ".venv", "venv", "env",
    "node_modules", ".mypy_cache", ".pytest_cache", "build", "dist",
}

# ---------------------------------------------------------------------------
# Embedding / search
# ---------------------------------------------------------------------------
MAX_TOKENS: int = 512   # RoBERTa/CodeBERT hard limit
BATCH_SIZE: int = 16
TOP_K: int = 5
