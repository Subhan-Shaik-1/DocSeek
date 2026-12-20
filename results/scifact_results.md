# Retrieval results - BEIR scifact

5,183 documents, 300 test queries, embeddings: `sentence-transformers/all-MiniLM-L6-v2`

| Mode | nDCG@10 | Recall@10 | MRR@10 | P@1 | Recall@1 | ms_per_query |
|---|---|---|---|---|---|---|
| hybrid | 0.6865 | 0.8286 | 0.6458 | 0.5367 | 0.5152 | 24.0 |
| semantic | 0.6479 | 0.7900 | 0.6055 | 0.5033 | 0.4846 | 8.6 |
| keyword | 0.6670 | 0.7906 | 0.6352 | 0.5467 | 0.5259 | 9.0 |
