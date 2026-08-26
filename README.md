# Blackletter

Hybrid retrieval over a messy commercial-contract corpus, with a **hand-labeled eval harness** that scores retrieval (and optionally generation) instead of demoing a chatbot.

The point of the project is not “we plugged in a vector database.” It is that **clause-level retrieval quality is measurable**, that BM25 and embeddings fail on different questions, and that an amendment, a side letter, and two look-alike NDAs will punish a pipeline that cannot distinguish them.

## Why contracts

Legal text is hostile to naive RAG:

- Defined terms and cross-references (`Section 8.1`, `Excluded Claims`).
- An **amendment that deletes and replaces** a liability cap (12 months → 24 months) without restating the rest of the MSA.
- Two mutual NDAs that a dense embedder will treat as near-duplicates — one has a **residuals clause**, the other **expressly forbids unaided-memory use**.
- A **most-favored-customer term that lives only in a side letter**, never mentioned in the MSA body.
- Customer paper (Hexagon) with a different cap, Texas law, and an explicit *no MFN* sentence — easy to mix with ACME’s Delaware form.

If retrieval is wrong, the answer is confidently wrong. That is the job.

## Architecture

```
corpus/*.md
    │  legal-aware chunker (one chunk per {#clause} heading)
    ▼
 BM25 (Okapi)  ──┐
                 ├── Reciprocal Rank Fusion ──► optional rerank ──► generate + cite
 dense vectors ──┘
    memory (numpy) or Qdrant
```

| Piece | Default | Upgrade path |
|---|---|---|
| Sparse | In-process BM25 | — |
| Dense | Token hashing (`EMBEDDING_PROVIDER=hash`) so the repo runs cold | `local` MiniLM or `openai` `text-embedding-3-small` |
| Fuse | RRF, `k=60` | — |
| Rerank | Lexical overlap | `local` MiniLM cross-encoder or Cohere `rerank-english-v3.0` |
| Vectors | Numpy cosine | Qdrant (`VECTOR_BACKEND=qdrant`) |
| Generate | Extractive sentences + `[doc::clause]` cites | `OPENAI_API_KEY` → `gpt-4o-mini` |
| API | FastAPI | — |
| UI | Next.js query inspector + eval dashboard | — |

Generation is citation-gated. The model (or the extractive fallback) must point at clause IDs. Mixing Hexagon’s cap into an ACME answer is a retrieval failure you can see in the inspector.

## Eval (the differentiator)

`backend/data/gold/eval_set.json` is **30 questions labeled against source clause IDs**, not against a model. Categories:

| Category | What it tests |
|---|---|
| `factual` | Exact clause lookup (caps, notice windows, insurance) |
| `amendment` | Current vs original rule after Amendment No. 1 |
| `comparison` | Northwind vs Globex on the same topic |
| `trap` | Near-duplicate forms with opposite terms |
| `needle` | MFN only in the side letter |
| `negative` | Absence claims that are actually written down (“no MFN” on Hexagon paper) |

Metrics (no LLM-as-judge required):

- **Hit@k / Recall@k / Precision@k / MRR / nDCG@10** on gold `chunk_id`s
- **Faithfulness** — fraction of answer sentences lexically supported by retrieved context
- **Answer relevance** — token F1 vs the gold answer (a lower bound on semantic quality)
- **Citation precision** — cited IDs that were actually retrieved

The harness always ablates `bm25` | `dense` | `hybrid` | `hybrid+rerank` on the same gold set.

```bash
make eval          # retrieval only (fast)
make eval-full     # also generate answers
```

## Measured (hash embeddings, lexical rerank, 30 gold questions)

Cold-start defaults — no MiniLM download. This table is the argument of the repo:

| Retriever | Hit@5 | Recall@5 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | **100%** | **100%** | 0.821 | 0.858 |
| dense (hashing) | 73.3% | 70.0% | 0.556 | 0.570 |
| hybrid RRF | 80.0% | 76.7% | 0.702 | 0.733 |
| hybrid + rerank | 93.3% | 86.7% | 0.806 | 0.829 |

On this hash+lexical run, hybrid+rerank misses two questions BM25 gets: ACME’s Delaware governing-law clause (drowned by other `govlaw` chunks) and the SLA downtime exclusions. A cross-encoder is the intended fix, not more RRF. Switch `EMBEDDING_PROVIDER=local` and `RERANK_PROVIDER=local` after `pip install -r backend/requirements-ml.txt`, then rerun `make eval`.

Re-run numbers: `make eval`. The dashboard at `/eval` reads `backend/data/eval/sample_report.json` (checked in) or `latest_report.json` after a local run.

## Quick start

Python 3.11+ and Node 20+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements-dev.txt
cp .env.example .env

make test
make ingest
make api          # http://localhost:8000/docs
```

In another terminal:

```bash
cd frontend && npm install && npm run dev
```

Open [http://localhost:3000](http://localhost:3000). The Query page exposes retriever/rerank toggles and a score inspector. Eval runs the gold set; Corpus lists the ten documents.

### Real embeddings and rerank

```bash
pip install -r backend/requirements-ml.txt
```

In `.env`:

```
EMBEDDING_PROVIDER=local          # or openai
RERANK_PROVIDER=local             # or cohere
OPENAI_API_KEY=sk-...             # optional, for drafted answers
```

Then `make ingest` with `--force` (or `python -m blackletter ingest --force`).

### Qdrant

```bash
docker compose up qdrant
```

Set `VECTOR_BACKEND=qdrant` and `QDRANT_URL=http://localhost:6333`.

## Repository map

```
backend/data/corpus/          # 10 markdown contracts with stable {#anchors}
backend/data/gold/eval_set.json
backend/src/blackletter/
  chunking.py                 # clause-aware splitter
  store/bm25.py               # Okapi BM25
  store/dense.py              # numpy + optional Qdrant
  retrieve/hybrid.py          # RRF
  retrieve/rerank.py
  generate/answer.py          # extractive or OpenAI, with citations
  eval/harness.py             # ablation + metrics
  api.py                      # FastAPI
frontend/                     # Next.js inspector + eval UI
```

## Design notes

**Chunking is the first retrieval decision.** Naive 512-token windows smear an amendment replacement into neighboring publicity language and destroy the gold labels. Headings carry `{#8.1}`-style IDs so the eval set stays stable when prose is edited.

**Hybrid is not a slogan.** BM25 wins on rare tokens (`seventy-two hours`, `Harris County`, `SL-MFN`). Dense helps paraphrase (“how fast do they have to tell us about a breach?”). RRF is the cheap way to keep both; a cross-encoder is the expensive way to reorder the fused list.

**Extractive fallback is intentional.** A portfolio project that only answers when an API key is present is not an eval project. Without a key, Blackletter still retrieves, cites, and scores.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/query` | Retrieve (+ optional generate) |
| `GET` | `/api/corpus` | Document inventory |
| `GET` | `/api/gold` | Gold question list |
| `POST` | `/api/eval/run` | Write `data/eval/latest_report.json` |
| `GET` | `/api/eval/report` | Latest or sample report |
| `POST` | `/api/ingest` | Rebuild index |

`POST /api/query` body:

```json
{
  "question": "What law governs the Hexagon vendor MSA?",
  "top_k": 8,
  "retriever": "hybrid",
  "rerank": true,
  "generate": true
}
```

## Tests

```bash
cd backend && PYTHONPATH=src pytest -q
```

Tests assert every gold clause ID exists in the chunker output, that BM25 can surface the DPA 72-hour notice and the Globex no-residuals trap, and that hybrid+hash retrieves the side-letter MFN.
