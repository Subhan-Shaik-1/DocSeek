"""Benchmark keyword vs semantic vs hybrid retrieval on a BEIR dataset.

    python -m docseek.evaluate                     # SciFact: 5,183 abstracts, 300 test queries
    python -m docseek.evaluate --dataset nfcorpus  # any BEIR dataset name
    python -m docseek.evaluate --data-dir path/to/beir_folder   # already-downloaded data

Writes results/<dataset>_results.{json,md} and results/<dataset>_comparison.png.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

from .config import Settings
from .embeddings import Embedder, HashingEmbedder
from .metrics import Qrels, evaluate_run
from .search import MODES, DocSearch

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
ROOT = Path(__file__).resolve().parents[2]


def download_beir(name: str, target: Path) -> Path:
    folder = target / name
    if (folder / "corpus.jsonl").exists():
        return folder
    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading BEIR '{name}' ...")
    with urllib.request.urlopen(BEIR_URL.format(name=name), timeout=120) as resp:
        zipfile.ZipFile(io.BytesIO(resp.read())).extractall(target)
    return folder


def load_beir(folder: Path, split: str = "test"):
    corpus: dict[str, str] = {}
    with open(folder / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            corpus[str(d["_id"])] = f"{d.get('title', '')}. {d.get('text', '')}".strip(". ")
    queries: dict[str, str] = {}
    with open(folder / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            queries[str(q["_id"])] = q["text"]
    qrels: Qrels = {}
    with open(folder / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for qid, did, score in reader:
            qrels.setdefault(qid, {})[did] = int(score)
    queries = {q: t for q, t in queries.items() if q in qrels}
    return corpus, queries, qrels


def run_benchmark(corpus: dict[str, str], queries: dict[str, str], qrels: Qrels,
                  embedder: Embedder | None = None, settings: Settings | None = None,
                  depth: int = 100) -> dict[str, dict[str, float]]:
    engine = DocSearch(settings, embedder)
    doc_ids = list(corpus)
    engine.add_texts([corpus[d] for d in doc_ids], names=doc_ids)
    t0 = time.perf_counter()
    engine.build()
    build_s = time.perf_counter() - t0
    print(f"Indexed {len(doc_ids):,} documents in {build_s:.1f}s with {engine.embedder.name}")

    results: dict[str, dict[str, float]] = {}
    for mode in MODES:
        run, t0 = {}, time.perf_counter()
        for qid, text in queries.items():
            run[qid] = [r.chunk.doc_name for r in engine.search(text, mode=mode, top_k=depth)]
        ms = 1000 * (time.perf_counter() - t0) / max(len(queries), 1)
        results[mode] = {**evaluate_run(run, qrels), "ms_per_query": ms}
        print(f"  {mode:<8} nDCG@10={results[mode]['nDCG@10']:.4f}  "
              f"Recall@10={results[mode]['Recall@10']:.4f}  MRR@10={results[mode]['MRR@10']:.4f}"
              f"  ({ms:.1f} ms/query)")
    return results


def write_report(results: dict, dataset: str, n_docs: int, n_queries: int,
                 model: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"dataset": dataset, "documents": n_docs, "queries": n_queries,
               "embedding_model": model, "results": results}
    (out_dir / f"{dataset}_results.json").write_text(json.dumps(payload, indent=2))

    cols = ["nDCG@10", "Recall@10", "MRR@10", "P@1", "Recall@1", "ms_per_query"]
    lines = [f"# Retrieval results - BEIR {dataset}", "",
             f"{n_docs:,} documents, {n_queries} test queries, embeddings: `{model}`", "",
             "| Mode | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for mode, m in results.items():
        cells = [f"{m[c]:.1f}" if c == "ms_per_query" else f"{m[c]:.4f}" for c in cols]
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    (out_dir / f"{dataset}_results.md").write_text("\n".join(lines) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    metrics = ["nDCG@10", "Recall@10", "MRR@10"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    width = 0.8 / len(results)
    for i, (mode, m) in enumerate(results.items()):
        xs = [j + i * width for j in range(len(metrics))]
        bars = ax.bar(xs, [m[k] for k in metrics], width, label=mode)
        ax.bar_label(bars, fmt="%.3f", fontsize=7)
    ax.set_xticks([j + width * (len(results) - 1) / 2 for j in range(len(metrics))], metrics)
    ax.set_ylim(0, 1)
    ax.set_title(f"BEIR {dataset}: keyword vs semantic vs hybrid")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"{dataset}_comparison.png", dpi=150)
    plt.close(fig)


def update_readme(results: dict, dataset: str, n_docs: int, n_queries: int, model: str,
                  readme: Path = ROOT / "README.md") -> bool:
    """Replace the block between the RESULTS markers in README.md with a results table."""
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if not readme.exists():
        return False
    text = readme.read_text(encoding="utf-8")
    if start not in text or end not in text:
        return False
    best = max(results, key=lambda m: results[m]["nDCG@10"])
    rows = "\n".join(
        f"| {'**' + m + '**' if m == best else m} | {r['nDCG@10']:.3f} | {r['Recall@10']:.3f} "
        f"| {r['MRR@10']:.3f} | {r['ms_per_query']:.0f} |" for m, r in results.items())
    block = (f"{start}\n**Benchmark – BEIR {dataset}** ({n_queries} test queries, "
             f"{n_docs:,} documents, `{model.split('/')[-1]}`)\n\n"
             "| Mode | nDCG@10 | Recall@10 | MRR@10 | ms / query |\n|---|---|---|---|---|\n"
             f"{rows}\n\n![Benchmark chart](results/{dataset}_comparison.png)\n{end}")
    pre, rest = text.split(start, 1)
    readme.write_text(pre + block + rest.split(end, 1)[1], encoding="utf-8")
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="scifact")
    p.add_argument("--data-dir", type=Path, default=None, help="existing BEIR folder")
    p.add_argument("--split", default="test")
    p.add_argument("--max-queries", type=int, default=None)
    p.add_argument("--offline", action="store_true",
                   help="use the hashing embedder (no model download; not semantic)")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--no-readme", action="store_true", help="do not update README.md")
    args = p.parse_args(argv)

    folder = args.data_dir or download_beir(args.dataset, ROOT / "data" / "beir")
    corpus, queries, qrels = load_beir(folder, args.split)
    if args.max_queries:
        queries = dict(list(queries.items())[: args.max_queries])
        qrels = {q: qrels[q] for q in queries}
    embedder = HashingEmbedder() if args.offline else None
    settings = Settings()
    results = run_benchmark(corpus, queries, qrels, embedder, settings)
    model = embedder.name if embedder else settings.embedding_model
    write_report(results, args.dataset, len(corpus), len(queries), model, args.out)
    print(f"Report written to {args.out}")
    if not args.offline and not args.no_readme and not args.max_queries and update_readme(
            results, args.dataset, len(corpus), len(queries), model):
        print("README.md results section updated")


if __name__ == "__main__":
    main()
