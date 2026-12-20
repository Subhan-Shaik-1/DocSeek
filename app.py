"""DocSeek - Streamlit UI.  Run:  streamlit run app.py"""

from __future__ import annotations

import hashlib
import html
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from docseek.answer import (  # noqa: E402
    extractive_answer,
    llm_answer,
    llm_available,
    llm_summary,
    summarize,
)
from docseek.config import Settings  # noqa: E402
from docseek.embeddings import HashingEmbedder, SentenceTransformerEmbedder  # noqa: E402
from docseek.keyword_index import tokenize  # noqa: E402
from docseek.loaders import DocumentError  # noqa: E402
from docseek.search import MODES, DocSearch  # noqa: E402

SAMPLE_DIR = ROOT / "sample_docs"
MODE_HELP = {
    "hybrid": "BM25 + embeddings merged with Reciprocal Rank Fusion (recommended)",
    "semantic": "Embeddings only - matches meaning and paraphrases",
    "keyword": "BM25 only - matches exact words, names and numbers",
}

st.set_page_config(page_title="DocSeek", page_icon="🔎", layout="wide")
st.markdown("""
<style>
.result {border:1px solid rgba(128,128,128,.25); border-radius:10px; padding:.8rem 1rem;
         margin-bottom:.7rem;}
.result .meta {font-size:.8rem; opacity:.7; margin-bottom:.3rem;}
mark {background:#fde68a; color:inherit; padding:0 .1rem; border-radius:3px;}
</style>""", unsafe_allow_html=True)

settings = Settings()


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90 MB)...")
def get_embedder(model_name: str):
    if settings.offline:
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_name, settings.batch_size)


@st.cache_resource(show_spinner="Indexing documents...", max_entries=4)
def build_engine(files: tuple[tuple[str, bytes], ...], chunk_size: int, overlap: int,
                 model_name: str):
    cfg = Settings()
    cfg.chunk_size, cfg.chunk_overlap, cfg.embedding_model = chunk_size, overlap, model_name
    engine = DocSearch(cfg, get_embedder(model_name))
    errors = []
    for name, data in files:
        try:
            engine.add_bytes(data, name)
        except DocumentError as exc:
            errors.append(str(exc))
    if engine.chunks:
        engine.build()
    return engine, errors


def highlight(text: str, query: str) -> str:
    safe = html.escape(text)
    terms = sorted(set(tokenize(query)), key=len, reverse=True)
    if not terms:
        return safe
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")\w*", re.IGNORECASE)
    return pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", safe)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("📄 Documents")
    uploads = st.file_uploader("Upload PDF, TXT or MD files", type=["pdf", "txt", "md"],
                               accept_multiple_files=True)
    use_sample = st.checkbox("Use the sample document", value=not uploads,
                             help=f"Files in {SAMPLE_DIR.name}/")
    st.header("⚙️ Search settings")
    mode = st.radio("Mode", MODES, format_func=str.capitalize,
                    captions=[MODE_HELP[m] for m in MODES])
    top_k = st.slider("Results", 1, 10, settings.top_k)
    with st.expander("Chunking"):
        chunk_size = st.slider("Chunk size (characters)", 300, 2000, settings.chunk_size, 100)
        overlap = st.slider("Overlap (characters)", 0, 400, settings.chunk_overlap, 25)
    use_llm = st.toggle("Generate answer with LLM (Groq)", value=llm_available(),
                        disabled=not llm_available(),
                        help="Set the GROQ_API_KEY environment variable to enable.")

files: list[tuple[str, bytes]] = []
too_big = []
for f in uploads or []:
    if f.size > settings.max_upload_mb * 1024 * 1024:
        too_big.append(f.name)
    else:
        files.append((f.name, f.getvalue()))
if use_sample:
    files += [(p.name, p.read_bytes()) for p in sorted(SAMPLE_DIR.glob("*"))
              if p.suffix.lower() in {".pdf", ".txt", ".md"}]

# ------------------------------------------------------------------ main
st.title("🔎 DocSeek")
st.caption("Hybrid keyword + semantic search over your documents, with cited answers.")

for name in too_big:
    st.warning(f"{name} is larger than {settings.max_upload_mb} MB and was skipped.")
if not files:
    st.info("Upload a document in the sidebar (or tick *Use the sample document*) to begin.")
    st.stop()

key = tuple(sorted(files, key=lambda x: hashlib.sha256(x[1]).hexdigest()))
engine, errors = build_engine(key, chunk_size, overlap, settings.embedding_model)
for err in errors:
    st.error(err)
if not engine.chunks:
    st.stop()

docs = sorted({c.doc_name for c in engine.chunks})
c1, c2, c3 = st.columns(3)
c1.metric("Documents", len(docs))
c2.metric("Pages", len({(c.doc_name, c.page) for c in engine.chunks}))
c3.metric("Chunks indexed", len(engine.chunks))

if len(docs) > 1:
    target = st.selectbox("Document to summarise", docs)
else:
    target = docs[0]
if st.button(f"📝 Summarize {target}"):
    doc_chunks = [c for c in engine.chunks if c.doc_name == target]
    with st.spinner("Summarising..."):
        try:
            summary = (llm_summary(doc_chunks, settings.llm_model) if use_llm
                       else summarize(doc_chunks, engine.embedder))
        except Exception as exc:
            st.warning(f"LLM summary failed ({exc}); showing extractive summary instead.")
            summary = summarize(doc_chunks, engine.embedder)
    st.subheader("Summary")
    st.markdown(summary.text.replace(" • ", "\n\n• "))
    st.caption(f"Sources: {' · '.join(summary.sources)}  —  method: {summary.method}")
    st.divider()

query = st.text_input("Ask a question or search",
                      placeholder="e.g. Which projects use FAISS?")
if not query.strip():
    st.stop()

results = engine.search(query, mode=mode, top_k=top_k)
if not results:
    st.warning("No matching passages. Try different words or switch to semantic mode.")
    st.stop()

st.subheader("Answer")
try:
    answer = (llm_answer(query, results, settings.llm_model) if use_llm
              else extractive_answer(query, results, engine.embedder))
except Exception as exc:  # network / API errors should not break the app
    st.warning(f"LLM answer failed ({exc}); showing extractive answer instead.")
    answer = extractive_answer(query, results, engine.embedder)
st.write(answer.text)
st.caption("Sources: " + " · ".join(f"[{i}] {s}" for i, s in enumerate(answer.sources, 1))
           + f"  —  method: {answer.method}")

st.subheader(f"Top {len(results)} passages ({mode})")
for r in results:
    st.markdown(
        f'<div class="result"><div class="meta">#{r.rank} · {html.escape(r.citation)} · '
        f'score {r.score:.3f}</div>{highlight(r.chunk.text, query)}</div>',
        unsafe_allow_html=True)
