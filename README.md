# ⌘ CodeSim — Semantic Code Search Engine

Search a codebase in plain English. Type *"find license plate detection code"*
and CodeSim returns the most semantically relevant functions — ranked by
similarity, with file, line, and score. This is the same family of technology
behind GitHub Copilot's code understanding and semantic navigation.

## How it works

1. **Extract** — Parses `.py` files with Python's `ast` module and pulls out every
   function and method (signature + body + location). Files with syntax errors
   fall back to a regex scan so one bad file never sinks the run.
2. **Embed** — Generates embeddings with Microsoft **CodeBERT** (`microsoft/codebert-base`)
   using mean-pooling over token states and L2 normalization.
3. **Index** — Builds a **FAISS** `IndexFlatIP` (inner product = cosine on
   normalized vectors), wrapped in an `IndexIDMap` so each vector maps back to
   its function.
4. **Search** — Embeds the query with the *same* model and returns the top-k
   matches. FAISS retrieval itself is sub-millisecond.

```mermaid
flowchart LR
    A[.py files] --> B[AST extract<br/>functions + methods]
    B --> C[Embed<br/>CodeBERT, mean-pool, L2]
    C --> D[(FAISS<br/>IndexFlatIP + IDMap)]
    Q[NL query] --> E[Embed same model]
    E --> D
    D --> F[Top-k ranked<br/>functions + scores]
```

## Project structure

```
codesim/
├── data/
│   ├── codebase/                # drop Python repos here
│   └── extracted_functions.json # produced by extract.py
├── src/
│   ├── config.py    # paths, model, params
│   ├── extract.py   # codebase -> functions (AST, regex fallback)
│   ├── embed.py     # functions -> embeddings (CodeBERT, mean-pool)
│   ├── index.py     # embeddings -> FAISS index
│   ├── search.py    # query -> top-k functions
│   └── app.py       # Streamlit UI
├── models/          # cached embeddings.npy + metadata.json (auto)
├── faiss_index/     # codesim.index + id_to_metadata.json (auto)
├── requirements.txt
└── README.md
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Add code to search. Easiest: clone your own repo as test data:
git clone https://github.com/HeliGitGenius/repo-rag.git data/codebase/repo-rag

# 2. Build the pipeline (CodeBERT downloads once, ~500 MB, CPU is fine)
python src/extract.py
python src/embed.py
python src/index.py

# 3. Launch
streamlit run src/app.py
```

CLI search without the UI:

```bash
python src/search.py "find the function that decodes license plates"
```

## Example queries

- "find license plate detection code"
- "API route handlers for bookings"
- "database connection setup"
- "data preprocessing pipeline"

## Choosing the model

The default is CodeBERT (the GitHub Copilot / Code|AI lineage). **Be aware:**
CodeBERT was trained with masked language modeling, not a retrieval objective,
so raw mean-pooled embeddings give only *decent* natural-language→code matching.
For stronger retrieval, swap the model with no other code changes:

```bash
export CODESIM_MODEL=flax-sentence-embeddings/st-codesearch-distilroberta-base
# or: microsoft/unixcoder-base
# or (fast, general, 384-d): sentence-transformers/all-MiniLM-L6-v2
```

The pipeline reads the embedding dimension dynamically, so any of these work.

## Performance

- **FAISS retrieval:** sub-millisecond for hundreds–thousands of functions
  (`IndexFlatIP` is exact search).
- **End-to-end query latency** is dominated by embedding the query (one model
  forward pass on CPU, tens of ms), not the search.
- Embedding the codebase happens once and is cached to `models/`.

## Tech stack

CodeBERT (Hugging Face `transformers`) · FAISS (Meta AI) · Python `ast` ·
NumPy · Streamlit

## Notes

- No GPU required — CodeBERT runs on CPU for inference.
- `<FUNC>` / `<QUERY>` markers in the formatted inputs are plain text, not
  special tokens — they aid readability but don't change model behavior.
- `models/` and `faiss_index/` are gitignored (rebuildable from the pipeline).
