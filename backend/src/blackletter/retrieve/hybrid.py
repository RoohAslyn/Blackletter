from __future__ import annotations

from collections import defaultdict

from blackletter.models import Chunk, RetrievedChunk, ScoreBreakdown


def rrf_fuse(
    bm25: list[tuple[int, float]],
    dense: list[tuple[int, float]],
    k: int = 60,
) -> list[tuple[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    for rank, (idx, _) in enumerate(bm25, start=1):
        scores[idx] += 1.0 / (k + rank)
    for rank, (idx, _) in enumerate(dense, start=1):
        scores[idx] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def to_retrieved(
    chunks: list[Chunk],
    ranked: list[tuple[int, float]],
    *,
    bm25_scores: dict[int, float] | None = None,
    dense_scores: dict[int, float] | None = None,
    rrf_scores: dict[int, float] | None = None,
    rerank_scores: dict[int, float] | None = None,
    limit: int,
) -> list[RetrievedChunk]:
    out: list[RetrievedChunk] = []
    for rank, (idx, _fused) in enumerate(ranked[:limit], start=1):
        chunk = chunks[idx]
        out.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                clause_id=chunk.clause_id,
                heading=chunk.heading,
                doc_title=chunk.doc_title,
                doc_type=chunk.doc_type,
                text=chunk.text,
                rank=rank,
                scores=ScoreBreakdown(
                    bm25=bm25_scores.get(idx) if bm25_scores else None,
                    dense=dense_scores.get(idx) if dense_scores else None,
                    rrf=rrf_scores.get(idx) if rrf_scores else None,
                    rerank=rerank_scores.get(idx) if rerank_scores else None,
                ),
            )
        )
    return out
