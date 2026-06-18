"""
eval.py
=======
A tiny retrieval-quality check for CodeSim. It runs a fixed set of
(query -> expected function) pairs and reports recall@1 and recall@5 — so you
can judge quality with a number instead of by eye, and compare models.

The gold set below targets functions in the repo-rag project (clone it into
data/codebase/ as the quick-start suggests). Edit GOLD to match whatever you
index. A pair "hits" if the expected name appears in a retrieved result's
function_name (case-insensitive substring), so "retrieve" matches
"Retriever.retrieve".

Run:
    python src/eval.py

Compare models:
    python src/embed.py --force && python src/index.py && python src/eval.py
    set CODESIM_MODEL=flax-sentence-embeddings/st-codesearch-distilroberta-base
    python src/embed.py --force && python src/index.py && python src/eval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import MODEL_NAME  # noqa: E402
from search import search  # noqa: E402

# (natural-language query, substring expected in the right function's name)
GOLD: list[tuple[str, str]] = [
    ("extract text from a pdf file", "extract_pages"),
    ("split text into overlapping chunks", "chunk_pdf"),
    ("create a recursive text splitter", "make_splitter"),
    ("embed text into vectors", "embed_texts"),
    ("build the vector database index", "build_index"),
    ("retrieve the most similar chunks for a query", "retrieve"),
    ("generate a grounded answer from context", "generate_answer"),
    ("format the prompt with the retrieved context", "build_prompt"),
]

K = 5


def run_eval() -> None:
    hits_at_1 = 0
    hits_at_k = 0
    print(f"\nModel: {MODEL_NAME}   |   gold queries: {len(GOLD)}   |   k={K}\n")
    print(f"{'result':<7}{'query':<48}{'expected':<22}top-1 returned")
    print("-" * 100)

    for query, expected in GOLD:
        results = search(query, k=K)
        names = [r["function_name"] for r in results]
        top1 = names[0] if names else "(none)"

        in_top1 = bool(names) and expected.lower() in names[0].lower()
        in_topk = any(expected.lower() in n.lower() for n in names)
        hits_at_1 += int(in_top1)
        hits_at_k += int(in_topk)

        mark = "PASS" if in_topk else "MISS"
        print(f"{mark:<7}{query[:46]:<48}{expected:<22}{top1}")

    n = len(GOLD)
    print("-" * 100)
    print(f"\nrecall@1 = {hits_at_1}/{n} = {hits_at_1 / n:.0%}")
    print(f"recall@{K} = {hits_at_k}/{n} = {hits_at_k / n:.0%}\n")


if __name__ == "__main__":
    run_eval()
