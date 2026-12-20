# 🔎 DocSeek — Hybrid Semantic Search over PDFs

[![CI](https://github.com/Subhan-Shaik-1/DocSeek/actions/workflows/ci.yml/badge.svg)](https://github.com/Subhan-Shaik-1/DocSeek/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-vector%20search-4B8BBE)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Upload PDFs, ask questions in plain English, and get **ranked passages with page citations**
plus a short **cited answer**. DocSeek combines **BM25 keyword search** and **dense semantic
search** (Sentence Transformers + FAISS) using **Reciprocal Rank Fusion**, and its retrieval
quality is **measured on the BEIR SciFact benchmark** rather than eyeballed.

<!-- RESULTS:START -->
**Benchmark – BEIR scifact** (300 test queries, 5,183 documents, `all-MiniLM-L6-v2`)

| Mode | nDCG@10 | Recall@10 | MRR@10 | ms / query |
|---|---|---|---|---|
| **hybrid** | 0.687 | 0.829 | 0.646 | 24 |
| semantic | 0.648 | 0.790 | 0.606 | 9 |
| keyword | 0.667 | 0.791 | 0.635 | 9 |

![Benchmark chart](results/scifact_comparison.png)
<!-- RESULTS:END -->

---

## Features

- **Three search modes** – `keyword` (BM25), `semantic` (embeddings + FAISS) and `hybrid`
  (both, merged with Reciprocal Rank Fusion – the default).
- **PDF, TXT and Markdown ingestion** with PyMuPDF – fixes hyphenated line breaks, ignores PDF
  line wrapping, and reports scanned PDFs that have no extractable text.
- **Sentence-aware chunking with overlap** – chunks never cut a sentence in half, neighbouring
  chunks share trailing sentences, and every chunk keeps its **page number** for citations.
- **Cited answers** – an extractive answer that needs no API key, or optional
  **retrieval-augmented generation** with an LLM via the Groq API (`GROQ_API_KEY`), restricted to
  the retrieved passages and required to cite them.
- **One-click document summary** – picks the sentences closest to the document's overall meaning
  using Maximal Marginal Relevance (so they don't repeat), or an LLM summary when a key is set.
- **Benchmark harness** – Precision@k, Recall@k, MRR and nDCG@k on any BEIR dataset, comparing
  all three modes and writing a Markdown report and chart.
- **Engineering** – typed, modular package (`src/docseek`), 31 unit tests, Ruff linting,
  GitHub Actions CI on Python 3.10 and 3.12, Dockerfile, index save/load.

## How it works

```
PDF / TXT / MD
     │  loaders.py      PyMuPDF text extraction, cleanup, page numbers
     ▼
  chunking.py           whole-sentence chunks (~800 chars, 150 overlap)
     │
     ├──► embeddings.py + vector_index.py   all-MiniLM-L6-v2 → normalised vectors → FAISS (cosine)
     └──► keyword_index.py                  BM25 (rank-bm25)
                    │
                    ▼
              fusion.py         Reciprocal Rank Fusion: score(d) = Σ 1 / (60 + rank)
                    │
                    ▼
              answer.py         extractive answer  or  LLM answer (RAG) with [n] citations
                    │
                    ▼
                app.py          Streamlit UI with highlighted passages
```

**Why hybrid?** BM25 is precise on exact words, names and numbers but misses synonyms;
embeddings match meaning but can miss rare exact terms. Reciprocal Rank Fusion only uses ranks,
so the two very differently scaled scores can be merged without normalisation or tuning.

## Quick start

```bash
git clone https://github.com/Subhan-Shaik-1/DocSeek.git
cd DocSeek
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the embedding model (~90 MB). Tick **Use the sample document** to try
it on `sample_docs/retrieval_primer.pdf`, or upload your own PDFs.

**Optional LLM answers:** create a free key at [console.groq.com](https://console.groq.com) and set
`GROQ_API_KEY` before starting the app (`set GROQ_API_KEY=...` on Windows,
`export GROQ_API_KEY=...` elsewhere).

### Use it from Python

```python
from docseek.search import DocSearch

engine = DocSearch()
engine.add_file("paper.pdf")
engine.build()
for r in engine.search("Which dataset was used for evaluation?", mode="hybrid", top_k=3):
    print(r.rank, r.citation, r.chunk.text[:120])
engine.save("indexes/paper")          # reload later with DocSearch.load("indexes/paper")
```

(`pip install -e .` once to make `docseek` importable anywhere.)

## Evaluation

```bash
pip install -e .
python -m docseek.evaluate              # downloads BEIR SciFact and runs all three modes
```

[SciFact](https://github.com/allenai/scifact) (part of the [BEIR benchmark](https://github.com/beir-cellar/beir))
pairs 300 scientific claims with the paper abstracts that support or refute them, out of a corpus
of 5,183 abstracts. The script indexes every abstract, runs each claim through keyword, semantic
and hybrid search, and reports nDCG@k, Recall@k, Precision@k, MRR@10 and latency to
`results/scifact_results.md`, `.json` and `results/scifact_comparison.png`.
Use `--dataset nfcorpus` (or any BEIR name) to test other domains.

## Tests and linting

```bash
pip install -r requirements-dev.txt
ruff check .
pytest --cov=docseek
```

The tests use a small dependency-free hashing embedder, so they run in about a second without
downloading any model. The same setting is available in the app (`DOCSEEK_OFFLINE=1`).

## Docker

```bash
docker build -t docseek .
docker run -p 8501:8501 -e GROQ_API_KEY=$GROQ_API_KEY docseek
```

The embedding model is downloaded at build time, so the container starts fast.

## Configuration

All settings can be overridden with environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `DOCSEEK_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Any Sentence Transformers model |
| `DOCSEEK_CHUNK_SIZE` / `DOCSEEK_CHUNK_OVERLAP` | `800` / `150` | Chunk length and overlap (characters) |
| `DOCSEEK_TOP_K` | `5` | Results shown |
| `DOCSEEK_RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `DOCSEEK_LLM_MODEL` | `llama-3.1-8b-instant` | Groq model for generated answers |
| `DOCSEEK_MAX_UPLOAD_MB` | `25` | Per-file upload limit |
| `DOCSEEK_OFFLINE` | `0` | `1` = hashing embedder, no download (not semantic) |

## Project structure

```
DocSeek/
├── app.py                     # Streamlit UI
├── src/docseek/
│   ├── config.py              # settings (env-overridable)
│   ├── loaders.py             # PDF/TXT/MD → pages
│   ├── chunking.py            # sentence-aware overlapping chunks
│   ├── embeddings.py          # Sentence Transformers + hashing embedder
│   ├── vector_index.py        # FAISS cosine index
│   ├── keyword_index.py       # BM25
│   ├── fusion.py              # Reciprocal Rank Fusion
│   ├── search.py              # DocSearch: ingest, build, search, save/load
│   ├── answer.py              # cited answers (extractive / LLM) + document summaries
│   ├── metrics.py             # P@k, Recall@k, MRR, nDCG@k
│   └── evaluate.py            # BEIR benchmark CLI
├── tests/                     # 31 pytest tests
├── sample_docs/               # demo PDF (generated by scripts/make_sample_pdf.py)
├── results/                   # benchmark reports
├── .github/workflows/ci.yml   # lint + tests on every push
├── Dockerfile
└── pyproject.toml
```

## Limitations and next steps

- Scanned PDFs need OCR first (e.g. Tesseract); DocSeek reports them instead of failing silently.
- `IndexFlatIP` is exact search; for millions of chunks, switch to FAISS HNSW or IVF indexes.
- A cross-encoder re-ranker on the top 20 hybrid results would likely improve precision further.

## References

- Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, 2009.
- Reimers & Gurevych, *Sentence-BERT*, EMNLP 2019.
- Cormack, Clarke & Buettcher, *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*, SIGIR 2009.
- Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of IR Models*, NeurIPS 2021.
- Wadden et al., *Fact or Fiction: Verifying Scientific Claims* (SciFact), EMNLP 2020.

## License

[MIT](LICENSE) © 2026 Subhan Shaik
