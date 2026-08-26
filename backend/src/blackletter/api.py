from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from blackletter.config import Settings, get_settings
from blackletter.eval.harness import load_gold, run_eval, write_report
from blackletter.generate.answer import build_generator, extract_citations
from blackletter.index import Index
from blackletter.models import QueryRequest, QueryResponse, TimingBreakdown

log = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    index = Index(settings)
    generator = build_generator(settings.openai_api_key, settings.openai_model)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        log.info("Ingesting corpus from %s", settings.corpus_dir)
        info = index.ingest(force=False)
        log.info("Index ready: %s", info)
        yield

    app = FastAPI(
        title="Blackletter",
        description="Hybrid retrieval over commercial contracts with a labeled eval harness.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "chunks": len(index.chunks),
            "embedding_provider": settings.embedding_provider,
            "rerank_provider": settings.rerank_provider,
            "generate_mode": generator.mode,
            "vector_backend": settings.vector_backend,
        }

    @app.get("/api/corpus")
    def corpus() -> dict[str, Any]:
        return {"documents": index.corpus_listing(), "chunks": len(index.chunks)}

    @app.get("/api/gold")
    def gold() -> dict[str, Any]:
        dataset_id, items = load_gold(settings.gold_path)
        return {
            "dataset_id": dataset_id,
            "n": len(items),
            "items": [
                {
                    "id": g.id,
                    "question": g.question,
                    "category": g.category,
                    "difficulty": g.difficulty,
                    "n_relevant": len(g.relevant_chunk_ids),
                }
                for g in items
            ],
        }

    @app.post("/api/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        if not index.chunks:
            raise HTTPException(503, "Index not ready")
        t0 = time.perf_counter()
        t_ret = time.perf_counter()
        retrieved = index.retrieve(
            req.question,
            top_k=req.top_k,
            retriever=req.retriever,
            rerank=req.rerank,
        )
        retrieve_ms = (time.perf_counter() - t_ret) * 1000
        # retrieve() includes rerank; split is approximate for the inspector
        rerank_ms = 0.0 if not req.rerank else min(retrieve_ms * 0.35, retrieve_ms)
        retrieve_only = retrieve_ms - rerank_ms
        answer = ""
        citations: list[str] = []
        gen_ms = 0.0
        if req.generate:
            t_g = time.perf_counter()
            answer = generator.generate(req.question, retrieved)
            gen_ms = (time.perf_counter() - t_g) * 1000
            citations = extract_citations(answer)
        total = (time.perf_counter() - t0) * 1000
        return QueryResponse(
            question=req.question,
            answer=answer,
            mode=generator.mode if req.generate else "retrieve_only",
            citations=citations,
            retrieved=retrieved,
            timings=TimingBreakdown(
                retrieve_ms=round(retrieve_only, 1),
                rerank_ms=round(rerank_ms, 1),
                generate_ms=round(gen_ms, 1),
                total_ms=round(total, 1),
            ),
            retriever=req.retriever,
            rerank=req.rerank,
        )

    @app.post("/api/ingest")
    def ingest(force: bool = False) -> dict[str, Any]:
        return index.ingest(force=force)

    @app.get("/api/eval/report")
    def eval_report() -> dict[str, Any]:
        path = settings.eval_dir / "latest_report.json"
        sample = settings.eval_dir / "sample_report.json"
        target = path if path.exists() else sample
        if not target.exists():
            raise HTTPException(404, "No eval report yet. POST /api/eval/run")
        import json

        return json.loads(target.read_text(encoding="utf-8"))

    @app.post("/api/eval/run")
    def eval_run(generate: bool = True) -> dict[str, Any]:
        report = run_eval(index, generator, settings, generate=generate)
        dest = settings.eval_dir / "latest_report.json"
        write_report(report, dest)
        write_report(report, settings.eval_dir / "sample_report.json")
        return {
            "ok": True,
            "path": str(dest),
            "retrievers": [
                {
                    "name": r.name,
                    "hit_at_5": r.hit_at_5,
                    "recall_at_5": r.recall_at_5,
                    "mrr": r.mrr,
                    "faithfulness": r.faithfulness,
                    "answer_relevance": r.answer_relevance,
                }
                for r in report.by_retriever
            ],
        }

    return app


app = create_app()
