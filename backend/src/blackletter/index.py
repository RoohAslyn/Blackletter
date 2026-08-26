from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from blackletter.chunking import corpus_fingerprint, load_corpus
from blackletter.config import Settings
from blackletter.models import Chunk, RetrievedChunk
from blackletter.retrieve.embeddings import Embedder, build_embedder
from blackletter.retrieve.hybrid import rrf_fuse, to_retrieved
from blackletter.retrieve.rerank import build_reranker, rerank_indices
from blackletter.store.bm25 import BM25Index
from blackletter.store.dense import MemoryDenseIndex, QdrantDenseIndex

log = logging.getLogger(__name__)


class Index:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.chunks: list[Chunk] = []
        self.bm25 = BM25Index()
        self.dense = MemoryDenseIndex()
        self.embedder: Embedder | None = None
        self.reranker = None
        self.embeddings: np.ndarray | None = None
        self.fingerprint: str = ""

    def _embedder(self) -> Embedder:
        if self.embedder is None:
            s = self.settings
            log.info("Loading embedder provider=%s", s.embedding_provider)
            self.embedder = build_embedder(
                s.embedding_provider,
                s.embedding_model,
                s.openai_api_key,
                s.openai_embedding_model,
            )
        return self.embedder

    def _reranker(self):
        if self.reranker is None:
            s = self.settings
            log.info("Loading reranker provider=%s", s.rerank_provider)
            self.reranker = build_reranker(
                s.rerank_provider, s.rerank_model, s.cohere_api_key
            )
        return self.reranker

    def ingest(self, force: bool = False) -> dict:
        s = self.settings
        s.index_dir.mkdir(parents=True, exist_ok=True)
        fp = corpus_fingerprint(s.corpus_dir)
        manifest_path = s.index_dir / "manifest.json"
        if not force and manifest_path.exists():
            man = json.loads(manifest_path.read_text())
            if man.get("fingerprint") == fp and (s.index_dir / "chunks.jsonl").exists():
                self.load()
                return {"status": "loaded", "chunks": len(self.chunks), "fingerprint": fp}

        self.chunks = load_corpus(s.corpus_dir)
        self.bm25.build(self.chunks)
        embedder = self._embedder()
        texts = [c.indexed_text for c in self.chunks]
        self.embeddings = embedder.embed_documents(texts)
        if s.vector_backend == "qdrant":
            q = QdrantDenseIndex(s.qdrant_url, s.qdrant_collection, embedder.dim)
            q.build(self.embeddings, self.chunks)
            self.dense = q  # type: ignore[assignment]
        else:
            mem = MemoryDenseIndex()
            mem.build(self.embeddings)
            self.dense = mem
        self.fingerprint = fp
        self._persist()
        return {"status": "ingested", "chunks": len(self.chunks), "fingerprint": fp}

    def _persist(self) -> None:
        s = self.settings
        with (s.index_dir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for c in self.chunks:
                fh.write(c.model_dump_json() + "\n")
        assert self.embeddings is not None
        np.save(s.index_dir / "embeddings.npy", self.embeddings)
        man = {
            "fingerprint": self.fingerprint,
            "n_chunks": len(self.chunks),
            "embedding_provider": s.embedding_provider,
            "dim": int(self.embeddings.shape[1]),
        }
        (s.index_dir / "manifest.json").write_text(json.dumps(man, indent=2))

    def load(self) -> None:
        s = self.settings
        chunks_path = s.index_dir / "chunks.jsonl"
        if not chunks_path.exists():
            raise FileNotFoundError("No index on disk; run ingest first")
        self.chunks = [
            Chunk.model_validate_json(line)
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.embeddings = np.load(s.index_dir / "embeddings.npy")
        self.bm25.build(self.chunks)
        mem = MemoryDenseIndex()
        mem.build(self.embeddings)
        self.dense = mem
        man = json.loads((s.index_dir / "manifest.json").read_text())
        self.fingerprint = man.get("fingerprint", "")
        if s.vector_backend == "qdrant":
            try:
                q = QdrantDenseIndex(
                    s.qdrant_url, s.qdrant_collection, int(self.embeddings.shape[1])
                )
                q.build(self.embeddings, self.chunks)
                self.dense = q  # type: ignore[assignment]
            except Exception as exc:  # noqa: BLE001
                log.warning("Qdrant unavailable, using memory index: %s", exc)

    def retrieve(
        self,
        question: str,
        *,
        top_k: int,
        retriever: str = "hybrid",
        rerank: bool = True,
    ) -> list[RetrievedChunk]:
        if not self.chunks:
            raise RuntimeError("Index is empty")
        cand_k = self.settings.hybrid_candidate_k
        bm25_hits = self.bm25.search(question, k=cand_k)
        bm25_map = {i: s for i, s in bm25_hits}

        dense_hits: list[tuple[int, float]] = []
        dense_map: dict[int, float] = {}
        if retriever in {"dense", "hybrid"}:
            qv = self._embedder().embed_query(question)
            dense_hits = self.dense.search(qv, k=cand_k)
            dense_map = {i: s for i, s in dense_hits}

        if retriever == "bm25":
            ranked = bm25_hits
            rrf_map = None
        elif retriever == "dense":
            ranked = dense_hits
            rrf_map = None
        else:
            ranked = rrf_fuse(bm25_hits, dense_hits, k=self.settings.rrf_k)
            rrf_map = {i: s for i, s in ranked}

        rerank_map: dict[int, float] | None = None
        rerank_ms_used = False
        if rerank and retriever != "bm25":
            rerank_ms_used = True
            keep = self.settings.rerank_k
            ranked, rerank_map = rerank_indices(
                question, self.chunks, ranked, self._reranker(), keep
            )
        elif rerank and retriever == "bm25":
            keep = self.settings.rerank_k
            ranked, rerank_map = rerank_indices(
                question, self.chunks, ranked, self._reranker(), keep
            )
            rerank_ms_used = True

        _ = rerank_ms_used
        return to_retrieved(
            self.chunks,
            ranked,
            bm25_scores=bm25_map,
            dense_scores=dense_map or None,
            rrf_scores=rrf_map,
            rerank_scores=rerank_map,
            limit=top_k,
        )

    def corpus_listing(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for c in self.chunks:
            rec = docs.setdefault(
                c.doc_id,
                {
                    "doc_id": c.doc_id,
                    "title": c.doc_title,
                    "doc_type": c.doc_type,
                    "clauses": 0,
                    "source_path": Path(c.source_path).name,
                },
            )
            rec["clauses"] += 1
        return sorted(docs.values(), key=lambda d: d["doc_id"])
