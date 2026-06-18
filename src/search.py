"""
search.py
=========
Query the FAISS index with a natural-language string and return the top-k most
semantically similar functions.

The query is embedded with the SAME model + pooling as the code (imported from
embed.py), so both live in one vector space. The index and id->metadata map are
loaded once and cached at module level.

Run:
    python src/search.py "find license plate detection code"
"""

from __future__ import annotations

import json
import logging
import sys

import faiss
import numpy as np

from config import ID_MAP_JSON, INDEX_FILE, TOP_K
from embed import embed_texts

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("search")

_index = None
_id_map: dict | None = None


def _ensure_loaded() -> None:
    """Load the FAISS index + id map once."""
    global _index, _id_map
    if _index is None:
        if not INDEX_FILE.exists() or not ID_MAP_JSON.exists():
            raise FileNotFoundError(
                "Index not found. Run: extract.py -> embed.py -> index.py"
            )
        _index = faiss.read_index(str(INDEX_FILE))
        _id_map = json.loads(ID_MAP_JSON.read_text(encoding="utf-8"))


def stats() -> dict:
    """Index stats for the UI (vector count + dimension)."""
    _ensure_loaded()
    assert _index is not None
    return {"functions": _index.ntotal, "dim": _index.d}


def embed_query(query: str) -> np.ndarray:
    """Embed one query. <QUERY> is a plain-text marker (not a special token)."""
    return embed_texts([f"<QUERY> {query}"])


def search(query: str, k: int = TOP_K) -> list[dict]:
    """Search for functions matching the query.

    Returns a list of dicts with keys: function_name, file_path, signature,
    score, code_preview (first 3 lines), and code (full snippet) + start_line.
    """
    if not query.strip():
        return []
    _ensure_loaded()
    assert _index is not None and _id_map is not None

    q = embed_query(query)
    k = min(k, _index.ntotal)
    if k == 0:
        return []

    scores, ids = _index.search(q, k)

    results: list[dict] = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        meta = _id_map.get(str(int(idx)))
        if meta is None:
            continue
        preview = "\n".join(meta["code"].splitlines()[:3])
        results.append(
            {
                "function_name": meta["function_name"],
                "file_path": meta["file_path"],
                "signature": meta["signature"],
                "score": round(float(score), 4),
                "code_preview": preview,
                "code": meta["code"],
                "start_line": meta["start_line"],
            }
        )
    return results


if __name__ == "__main__":
    user_query = " ".join(sys.argv[1:]) or "find license plate detection code"
    for i, r in enumerate(search(user_query), start=1):
        print(f"[{i}] score={r['score']}  {r['function_name']}")
        print(f"    {r['file_path']} : line {r['start_line']}")
        print(f"    {r['signature']}\n")
