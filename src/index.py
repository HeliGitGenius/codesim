"""
index.py
========
Build a FAISS index from the cached embeddings.

We use IndexFlatIP (inner product). Because the embeddings are L2-normalized,
inner product equals cosine similarity. We wrap it in IndexIDMap so each vector
carries an integer ID we can map back to its function metadata.

Run:
    python src/index.py
"""

from __future__ import annotations

import json
import logging

import faiss
import numpy as np

from config import (
    EMBEDDINGS_NPY,
    ID_MAP_JSON,
    INDEX_FILE,
    METADATA_JSON,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("index")


def run_indexing() -> tuple[int, int, float]:
    """Build + persist the FAISS index. Returns (n_vectors, dim, size_mb)."""
    if not EMBEDDINGS_NPY.exists():
        raise FileNotFoundError(f"{EMBEDDINGS_NPY} not found. Run embed.py first.")

    embeddings = np.load(EMBEDDINGS_NPY).astype("float32")
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("No embeddings to index. Run extract.py + embed.py first.")

    n, dim = embeddings.shape

    # IndexFlatIP = exact inner-product search; IDMap lets us attach IDs.
    index = faiss.IndexIDMap(faiss.IndexFlatIP(dim))
    ids = np.arange(n).astype("int64")
    index.add_with_ids(embeddings, ids)

    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))

    # id -> metadata mapping, keyed by the same sequential IDs
    records = json.loads(METADATA_JSON.read_text(encoding="utf-8"))
    id_to_meta = {str(i): rec for i, rec in enumerate(records)}
    ID_MAP_JSON.write_text(json.dumps(id_to_meta, indent=2), encoding="utf-8")

    size_mb = INDEX_FILE.stat().st_size / (1024 * 1024)
    logger.info("Index built: %d vectors, dimension %d, index file size: %.2f MB",
                n, dim, size_mb)
    return n, dim, size_mb


if __name__ == "__main__":
    run_indexing()
