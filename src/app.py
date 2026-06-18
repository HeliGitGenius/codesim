"""
app.py
======
Streamlit UI for CodeSim: Semantic Code Search.

Run:
    streamlit run src/app.py

The model + index load once via @st.cache_resource. Searching shows latency,
color-coded similarity scores, and the matching code. The sidebar has live
stats, a .py uploader, and a one-click re-index that runs the full pipeline.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import search as search_mod  # noqa: E402
from config import CODEBASE_DIR, INDEX_FILE, MODEL_NAME  # noqa: E402

st.set_page_config(page_title="CodeSim", page_icon="⌘", layout="wide")

EXAMPLE_QUERIES = [
    "find ANPR plate detection code",
    "REST API endpoint handlers",
    "database connection setup",
    "data preprocessing pipeline",
]

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500&family=JetBrains+Mono:wght@400;500;700&display=swap');
:root{
  --bg:#0d0e1c; --bg2:#14162e; --surface:rgba(28,30,58,0.55);
  --border:rgba(125,249,255,0.16); --cyan:#7df9ff; --violet:#bb9af7;
  --amber:#ffcb6b; --green:#9ece6a; --gray:#6b75a0; --text:#c8d3f5; --muted:#6b75a0;
  --mono:'JetBrains Mono',monospace; --display:'Space Grotesk',sans-serif; --body:'Inter',sans-serif;
}
.stApp{
  background:
    radial-gradient(42rem 30rem at 80% -10%, rgba(187,154,247,0.16), transparent 60%),
    radial-gradient(44rem 32rem at -6% 6%, rgba(125,249,255,0.15), transparent 55%),
    var(--bg);
  color:var(--text); font-family:var(--body);
}
[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:1080px; padding-top:2.4rem;}
.cs-eyebrow{font-family:var(--mono); font-size:0.78rem; letter-spacing:0.18em;
  text-transform:uppercase; color:var(--cyan); opacity:0.85; margin-bottom:0.3rem;}
.cs-title{font-family:var(--display); font-weight:700; font-size:3.2rem; line-height:1;
  margin:0 0 0.4rem; letter-spacing:-0.02em;
  background:linear-gradient(100deg,var(--cyan),var(--violet) 50%,var(--amber));
  background-size:240% 100%; -webkit-background-clip:text; background-clip:text;
  -webkit-text-fill-color:transparent; animation:sweep 9s linear infinite;}
@keyframes sweep{to{background-position:240% 0;}}
.cs-sub{color:var(--muted); margin:0 0 1.2rem;}
.stTextInput input{background:var(--bg2)!important; color:var(--text)!important;
  border:1px solid var(--border)!important; border-radius:12px!important;
  font-family:var(--mono)!important; padding:0.85rem 1rem!important; font-size:0.98rem!important;}
.stTextInput input:focus{border-color:var(--cyan)!important;
  box-shadow:0 0 0 3px rgba(125,249,255,0.18)!important;}
.stButton>button{font-family:var(--mono)!important; border:1px solid var(--border)!important;
  border-radius:10px!important; background:var(--bg2)!important; color:var(--text)!important;
  transition:all 0.12s ease!important;}
.stButton>button:hover{border-color:var(--cyan)!important; color:var(--cyan)!important;
  transform:translateY(-1px);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(20,22,46,0.95),rgba(13,14,28,0.95));
  border-right:1px solid var(--border);}
[data-testid="stSidebar"] *{color:var(--text);}
.cs-card{background:var(--surface); border:1px solid var(--border); border-left:3px solid var(--cyan);
  border-radius:12px; padding:0.9rem 1.1rem; margin-bottom:0.8rem; backdrop-filter:blur(8px);}
.cs-row{display:flex; align-items:center; gap:0.7rem; font-family:var(--mono); font-size:0.9rem;}
.cs-score{font-weight:700; padding:0.1rem 0.5rem; border-radius:6px; font-size:0.82rem;}
.cs-name{color:var(--text); font-weight:500;}
.cs-path{font-family:var(--mono); font-size:0.78rem; color:var(--muted); margin:0.35rem 0 0.5rem;}
.cs-path .ln{color:var(--amber);}
h1,h2,h3{font-family:var(--display);}
@media (prefers-reduced-motion:reduce){.cs-title{animation:none!important;}}
</style>
"""


@st.cache_resource(show_spinner="Loading model and index...")
def get_engine():
    """Warm the model + index once. Returns the search module, or None."""
    if not INDEX_FILE.exists():
        return None
    try:
        search_mod._ensure_loaded()
        search_mod.embed_query("warmup")  # pay the model-load cost up front
        return search_mod
    except Exception:
        return None


def reindex() -> tuple[int, int]:
    """Run the full pipeline: extract -> embed -> index. Returns (n, dim)."""
    from extract import run_extraction
    from embed import run_embedding
    from index import run_indexing

    run_extraction()
    n, dim = run_embedding(force=True)
    if n:
        run_indexing()
    get_engine.clear()
    search_mod._index = None  # force reload of the rebuilt index
    return n, dim


def score_color(score: float) -> str:
    if score > 0.8:
        return "var(--green)"
    if score > 0.6:
        return "var(--amber)"
    return "var(--gray)"


def render_result(r: dict) -> None:
    color = score_color(r["score"])
    st.markdown(
        f'<div class="cs-card">'
        f'<div class="cs-row">'
        f'<span class="cs-score" style="background:{color}22; color:{color};">'
        f'{r["score"]:.2f}</span>'
        f'<span class="cs-name">{r["function_name"]}()</span></div>'
        f'<div class="cs-path">{r["file_path"]} : <span class="ln">line {r["start_line"]}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.code(r["code"], language="python")


def sidebar() -> None:
    st.sidebar.markdown("### Index")
    engine = get_engine()
    if engine is None:
        st.sidebar.warning("No index yet. Add code, then re-index below.")
    else:
        s = engine.stats()
        st.sidebar.success(f"{s['functions']} functions · {s['dim']}-d")
    st.sidebar.caption(f"model · {MODEL_NAME}")

    st.sidebar.markdown("### Add code")
    uploads = st.sidebar.file_uploader(
        "Upload .py files", type=["py"], accept_multiple_files=True
    )
    if uploads:
        dest = CODEBASE_DIR / "uploaded"
        dest.mkdir(parents=True, exist_ok=True)
        for f in uploads:
            (dest / f.name).write_bytes(f.getbuffer())
        st.sidebar.info(f"Saved {len(uploads)} file(s). Hit Re-index.")
    st.sidebar.caption("Tip: drop whole repos into data/codebase/ directly.")

    if st.sidebar.button("Re-index codebase"):
        with st.spinner("Extracting → embedding → indexing..."):
            n, dim = reindex()
        st.sidebar.success(f"Indexed {n} functions ({dim}-d).") if n \
            else st.sidebar.error("No .py functions found in data/codebase/.")
        st.rerun()


def main() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="cs-eyebrow">// semantic code search</div>'
        '<div class="cs-title">CodeSim</div>'
        '<p class="cs-sub">Search your codebase in plain English. '
        'CodeBERT embeddings + FAISS, ranked by semantic similarity.</p>',
        unsafe_allow_html=True,
    )

    sidebar()

    if "query" not in st.session_state:
        st.session_state.query = ""

    # example chips
    cols = st.columns(len(EXAMPLE_QUERIES))
    for col, ex in zip(cols, EXAMPLE_QUERIES):
        if col.button(ex, key=f"chip_{ex}"):
            st.session_state.query = ex

    query = st.text_input(
        "query", key="query", label_visibility="collapsed",
        placeholder="e.g. find the function that decodes license plates",
    )
    k = st.slider("Results", 3, 10, 5)

    engine = get_engine()
    if not query:
        st.caption("Type a query or tap an example above.")
        return
    if engine is None:
        st.error("No index found. Use the sidebar to add code and re-index.")
        return

    t0 = time.perf_counter()
    results = engine.search(query, k=k)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    st.markdown(
        f'<p class="cs-path">found {len(results)} matches in '
        f'<span class="ln">{elapsed_ms:.0f} ms</span></p>',
        unsafe_allow_html=True,
    )
    if not results:
        st.info("No matches. Try a different phrasing or re-index more code.")
        return
    for r in results:
        render_result(r)


if __name__ == "__main__":
    main()
