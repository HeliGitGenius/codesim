"""
embed.py
========
Embed the extracted snippets with a transformer (default: microsoft/codebert-base).

We mean-pool the last hidden states over real tokens (better than the [CLS]
token for similarity) and L2-normalize, so inner product == cosine similarity.

This module also exposes `embed_texts()` and `load_model()` so search.py can
reuse the EXACT same model + pooling for queries — critical for the query and
the code to land in the same vector space.

Run:
    python src/embed.py            # embeds (skips if cache exists)
    python src/embed.py --force    # re-embeds everything
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from config import (
    BATCH_SIZE,
    EMBEDDINGS_NPY,
    EXTRACTED_JSON,
    MAX_TOKENS,
    METADATA_JSON,
    MODEL_NAME,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("embed")

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_tokenizer = None
_model = None


def load_model():
    """Load tokenizer + model once and cache at module level."""
    global _tokenizer, _model
    if _model is None:
        logger.info("Loading model '%s' on %s ...", MODEL_NAME, _DEVICE)
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModel.from_pretrained(MODEL_NAME).to(_DEVICE).eval()
    return _tokenizer, _model


def mean_pooling(model_output, attention_mask: torch.Tensor) -> torch.Tensor:
    """Average token embeddings, ignoring padding (per HF sentence-embed recipe)."""
    token_embeddings = model_output.last_hidden_state  # (batch, seq, hidden)
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    summed = torch.sum(token_embeddings * mask, 1)
    counts = torch.clamp(mask.sum(1), min=1e-9)
    return summed / counts


@torch.no_grad()
def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of strings -> (N, dim) float32 array, L2-normalized."""
    tokenizer, model = load_model()
    vectors: list[np.ndarray] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_TOKENS,
            return_tensors="pt",
        ).to(_DEVICE)
        out = model(**enc)
        pooled = mean_pooling(out, enc["attention_mask"])
        pooled = F.normalize(pooled, p=2, dim=1)  # cosine-ready
        vectors.append(pooled.cpu().numpy().astype("float32"))
    return np.vstack(vectors) if vectors else np.zeros((0, 0), dtype="float32")


def format_snippet(record: dict) -> str:
    """Format a function record into the string we embed.

    NOTE: <FUNC> is NOT a special token in CodeBERT's vocabulary — it's just a
    plain text marker. Harmless, and kept for readability/consistency with the
    query side, but it does not change the model's behavior.
    """
    return f"<FUNC> {record['signature']}\n{record['code']}"


def run_embedding(force: bool = False) -> tuple[int, int]:
    """Embed all extracted snippets (with caching). Returns (count, dim)."""
    if EMBEDDINGS_NPY.exists() and METADATA_JSON.exists() and not force:
        emb = np.load(EMBEDDINGS_NPY)
        logger.info("Cache hit: %d embeddings (dim %d). Use --force to rebuild.",
                    emb.shape[0], emb.shape[1] if emb.ndim == 2 else 0)
        return emb.shape[0], (emb.shape[1] if emb.ndim == 2 else 0)

    if not EXTRACTED_JSON.exists():
        raise FileNotFoundError(f"{EXTRACTED_JSON} not found. Run extract.py first.")

    records = json.loads(EXTRACTED_JSON.read_text(encoding="utf-8"))
    if not records:
        logger.warning("No functions to embed. Add code and re-run extract.py.")
        return 0, 0

    texts = [format_snippet(r) for r in records]
    logger.info("Embedding %d snippets...", len(texts))
    embeddings = embed_texts(texts)

    MODELS_DIR = EMBEDDINGS_NPY.parent
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_NPY, embeddings)
    METADATA_JSON.write_text(json.dumps(records, indent=2), encoding="utf-8")

    dim = embeddings.shape[1] if embeddings.ndim == 2 else 0
    logger.info("Embedded %d functions, embedding dimension: %d", len(records), dim)
    return len(records), dim


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Embed extracted functions.")
    p.add_argument("--force", action="store_true", help="Re-embed even if cached.")
    return p.parse_args()


if __name__ == "__main__":
    run_embedding(force=parse_args().force)
