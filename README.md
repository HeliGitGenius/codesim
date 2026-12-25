# CodeSim: semantic code search

Search a Python codebase in plain English. Ask for "break a document into overlapping pieces" and CodeSim finds `chunk_pdf()`, even though the words don't match. Results are ranked by similarity, with the file, line and score.

![CodeSim finding chunk_pdf() from a plain-English question](docs/screenshot.png)

## Results

I compared three embedding models on 1,000 functions from the CodeSearchNet Python test set. Each question is a function's description, and the model has to find the right function among all 1,000.

| Model | Right function first (recall@1) | In the top 5 (recall@5) |
|---|---|---|
| CodeBERT | 0.8% | 2.1% |
| all-MiniLM-L6-v2 | 78.2% | 91.9% |
| **st-codesearch-distilroberta-base** | **85.3%** | **95.0%** |

- With only the first line of the description, closer to a real search, the best model gets 74.0% and 89.9%.
- On four libraries released after CodeSearchNet, it drops to 62.8% and 84.9%, so expect lower numbers on your own code.

The full comparison, including a check for answer leakage, is in [`codesearch_evaluation.ipynb`](codesearch_evaluation.ipynb).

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
├── codesearch_evaluation.ipynb  # model comparison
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

The default is CodeBERT. It wasn't trained for search, and it scored lowest in the test above, so switch to the code search model for real use. No code changes are needed:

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
