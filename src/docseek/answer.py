"""Turn search results into an answer with citations.

* extractive_answer - always available, no API key: picks the sentences from the
  retrieved chunks that are most similar to the question.
* llm_answer - optional retrieval-augmented generation via the Groq API
  (set GROQ_API_KEY). The model may only use the retrieved passages and must cite them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .chunking import Chunk, split_sentences
from .embeddings import Embedder
from .search import SearchResult

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


@dataclass
class Answer:
    text: str
    sources: list[str]
    method: str


def extractive_answer(query: str, results: list[SearchResult], embedder: Embedder,
                      max_sentences: int = 3) -> Answer:
    candidates: list[tuple[str, int]] = []  # (sentence, index of source result)
    for idx, res in enumerate(results):
        for sent in split_sentences(res.chunk.text):
            if len(sent.split()) >= 5:
                candidates.append((sent, idx))
    if not candidates:
        return Answer("No relevant passage found.", [], "extractive")

    vectors = embedder.encode([query] + [s for s, _ in candidates])
    sims = vectors[1:] @ vectors[0]
    best = sorted(np.argsort(-sims)[:max_sentences])  # keep document order

    used: list[int] = []
    parts = []
    for i in best:
        sent, src = candidates[i]
        if src not in used:
            used.append(src)
        parts.append(f"{sent} [{used.index(src) + 1}]")
    return Answer(" ".join(parts), [results[i].citation for i in used], "extractive")


def summarize(chunks: list[Chunk], embedder: Embedder, max_sentences: int = 6,
              diversity: float = 0.6) -> Answer:
    """Extractive summary: sentences closest to the document's overall meaning (its
    mean embedding), picked with Maximal Marginal Relevance so they don't repeat."""
    sents: list[tuple[str, Chunk]] = [
        (s, c) for c in chunks for s in split_sentences(c.text) if 6 <= len(s.split()) <= 60]
    if not sents:
        return Answer("The document has too little text to summarise.", [], "summary")
    vecs = embedder.encode([s for s, _ in sents])
    centroid = vecs.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
    relevance = vecs @ centroid
    chosen: list[int] = []
    while len(chosen) < min(max_sentences, len(sents)):
        redundancy = (vecs @ vecs[chosen].T).max(axis=1) if chosen else np.zeros(len(sents))
        score = diversity * relevance - (1 - diversity) * redundancy
        score[chosen] = -np.inf
        chosen.append(int(np.argmax(score)))
    chosen.sort()  # keep reading order
    pages = sorted({(sents[i][1].doc_name, sents[i][1].page) for i in chosen})
    text = " ".join(f"• {sents[i][0]}" for i in chosen)
    return Answer(text, [f"{d}, p. {p}" for d, p in pages], "extractive summary")


def llm_summary(chunks: list[Chunk], model: str = "llama-3.1-8b-instant",
                max_chars: int = 12000, timeout: float = 60.0) -> Answer:
    """Summarise with the LLM; long documents are truncated to max_chars."""
    import requests

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set")
    text = "\n".join(c.text for c in chunks)[:max_chars]
    prompt = ("Summarise the following document in 5-7 concise bullet points. Use only "
              f"information from the document.\n\nDocument:\n{text}")
    resp = requests.post(
        GROQ_URL, headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "temperature": 0.2, "max_tokens": 500,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=timeout)
    resp.raise_for_status()
    docs = sorted({c.doc_name for c in chunks})
    return Answer(resp.json()["choices"][0]["message"]["content"].strip(), docs, f"llm:{model}")


def build_prompt(query: str, results: list[SearchResult]) -> str:
    context = "\n\n".join(f"[{i}] ({r.citation})\n{r.chunk.text}"
                          for i, r in enumerate(results, start=1))
    return (
        "Answer the question using ONLY the numbered passages below. Cite passages like [1]. "
        "If the passages do not contain the answer, say you could not find it.\n\n"
        f"Passages:\n{context}\n\nQuestion: {query}\nAnswer:"
    )


def llm_available() -> bool:
    return bool(os.environ.get("GROQ_API_KEY"))


def llm_answer(query: str, results: list[SearchResult], model: str = "llama-3.1-8b-instant",
               timeout: float = 30.0) -> Answer:
    import requests

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set")
    resp = requests.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "temperature": 0.1, "max_tokens": 400,
              "messages": [{"role": "user", "content": build_prompt(query, results)}]},
        timeout=timeout,
    )
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"].strip()
    return Answer(text, [r.citation for r in results], f"llm:{model}")
