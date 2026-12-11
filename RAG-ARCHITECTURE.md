# Day 1: RAG Architecture

## 1. Overview

A local RAG pipeline that answers questions from internal documents (PDF, Markdown/TXT, DOCX, CSV), with cited sources.

- **Ingestion (offline):** load → clean → chunk + metadata → embed → FAISS index
- **Query (online):** embed question → search index (top-k) → build prompt with numbered chunks → local LLM writes a cited answer

## 2. Components

| File | Job |
| --- | --- |
| `utils/loaders.py` | Reads PDF (per page), DOCX (paragraphs + tables), TXT/MD, CSV (20 rows per record) into `{text, page}` records |
| `utils/text_cleaner.py` | Unicode NFKC, joins hyphen-broken words, removes extra spaces and blank lines |
| `embeddings/embedder.py` | Wraps `bge-small-en-v1.5`; model + batch size from config; normalised vectors; BGE query prefix |
| `pipelines/ingest.py` | Full ingestion; saves 
  • `chunks.jsonl:`has one chunk per line. 
  • `doc_vecs.npy` :  holds the raw embeddings, one row per chunk
  • `index.faiss:`is the FAISS search index built from chunk vector. The query engine searches this.
  • `index_meta.json` : stores settings like the embedding model name and chunk count. |
| `retriever/query_engine.py` | Loads index once; returns top-k chunks with score, source, page |
| `generator/llm_client.py` | Calls Ollama (`/api/chat`); model, base URL, temperature, `num_ctx` from `config/model.yaml` |
| `pipelines/rag_answer.py` | Retrieve → augment (numbered context) → generate; prints answer + numbered sources |
| `evaluation/test_retrieval.py` | recall@5 on a fixed question set |
| `evaluation/compare_indexes.py` | Flat vs IVF vs HNSW: build time, query time, overlap with Flat |

TXT and MD use the same loader, because both are plain text.

## 3. Data

| Format | Files | Notes |
| --- | --- | --- |
| PDF | 5 | Annual reports from the Kaggle Enterprise RAG Challenge set |
| Markdown | 5 | Different annual reports from the same set (no report used twice) |
| CSV | 2 | Datablist sample (customers, 1,000 rows each) |
| DOCX | 1 | Sample personal loan policy (fictional "Demo Finance Ltd") |
| TXT | 1 | Sample home loan FAQ (same fictional company) |
- **Tokens per chunk (min / avg / max):** 4 / 387 / 500
- **Empty or scanned PDF pages skipped:** 9 pages across 4 PDFs
- **Embedding time:** ~9.5 minutes for 3,146 chunks on CPU (50 batches )

## 4. Design decisions

| Decision | Choice | Reason |
| --- | --- | --- |
| Chunk size | 500 tokens | `bge-small` reads max 512 tokens; anything longer is silently cut |
| Overlap | 80 tokens (16%) | Keeps sentences at chunk boundaries whole, with few duplicates |
| Splitter | Recursive, measured in model tokens | Cuts at paragraph → line → sentence → word, so chunks stay meaningful |
| Embedding model | `BAAI/bge-small-en-v1.5` (384 dims) | Runs fast on CPU; good retrieval quality |
| Similarity | Cosine (normalised vectors + inner product) | Score depends only on meaning, not vector length |
| Vector store | FAISS `IndexFlatIP` | Exact search; fast enough at 3,146 vectors; no server needed |
| Metadata | `chunk_id`, `source`, `page`, `type` (file extension), `tags` | Citations now; filters on Day 2 |
| Chunk id | `file::page-or-record::chunk-number` | Stable across reruns (not random) |
| Model check | Model name saved in `index_meta.json` | Query always uses the model that built the index |
| LLM | Ollama, model: `llama3.1:8b` | Local inference, no data leaves the network |
| LLM host | Mac on the local network (`base_url` in config) | Laptop has no GPU; CPU inference was too slow |
| LLM settings | temperature 0.1, `num_ctx` 8192, top_k 5 | Factual answers; prompt + context + answer fit in the window |

**Why FAISS and not Chroma or Qdrant:** the data is small (3,146 vectors), FAISS Flat is exact and fast at this size, it needs no server or Docker, and it lets me compare index types directly. Limitation: FAISS stores no metadata, so metadata lives in `chunks.jsonl`. With much more data, metadata filters or many users, Qdrant would be the better choice.

## 5. Index comparison (Flat vs IVF vs HNSW)

Run on my 3,146 saved vectors with `evaluation/compare_indexes.py`:

| Index | Build time (s) | Query time (ms) | Same results as Flat |
| --- | --- | --- | --- |
| Flat | 0.003 | TODO | 100% |
| IVF | 0.277 | TODO | 98% |
| HNSW | 0.73 | TODO | 100% |

**Conclusion:** at this size, Flat is the right choice: exact, fastest to build, and already instant to search. IVF missed some results because it searches only the nearest clusters (`nprobe`). HNSW matched Flat but cost more build time and memory for no gain here. HNSW becomes worth it at hundreds of thousands to millions of vectors.

## 6. Retrieval evaluation

10 test questions (`evaluation/test_questions.json`) across PDF, Markdown, DOCX and CSV.

**recall@5 = 6 / 10 = 60%** (Day 1 baseline)

| Result | Questions | Why |
| --- | --- | --- |
| Hit | 6 / 6 PDF + Markdown | Specific facts in focused chunks |
| Miss | 2 / 2 CSV (person names) | Semantic search is weak on names; each CSV chunk holds 20 rows |
| Miss | 2 / 2 DOCX | The whole policy is split into only 2 chunks, each mixing many topics, so the vector is "blurry" |

**Example miss:** "What is the processing fee?". The best DOCX chunk scored 0.57, while the 5th result needed about 0.61. Annual-report chunks about other fees ranked higher.

## 7. Generation (local LLM)

- Prompt template: `prompts/rag_answer.txt`. Answer only from the context, cite as [n], and say "I could not find this in the documents" if the answer is missing.
- Context: top-5 chunks, numbered and labelled with source and page.

**Issue found and fixed:** with top_k = 20, the prompt was about 10,000 tokens. Ollama's default context window is smaller, so it silently cut the prompt from the start. The rules and the best chunks were lost, and the model answered from its own knowledge with no citations. **Fix:** top_k back to 5, and `num_ctx: 8192` passed to Ollama.

**Results after the fix:**

| Test | Result |
| --- | --- |
| "How does credit underwriting work?" | Answer taken from the DOCX (650 score → manual review, 24-month write-off rule, 50% FOIR), cited as [1] |
| "What is the canteen menu?" (not in documents) | "I could not find this in the documents." (no hallucination) |
| Time per answer | 8-10 secs |

## 8. How to run

```bash
cd src
python -m pipelines.ingest                                   # build chunks + index
python -m retriever.query_engine "your question"             # retrieval only
python -m evaluation.test_retrieval                          # recall@5
python -m evaluation.compare_indexes                         # Flat vs IVF vs HNSW
python -m pipelines.rag_answer "your question"               # full RAG answer (needs Ollama running)
```