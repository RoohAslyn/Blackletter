from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrieverName = Literal["bm25", "dense", "hybrid"]
RerankMode = Literal["on", "off"]


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    clause_id: str
    heading: str
    doc_title: str
    doc_type: str
    text: str
    indexed_text: str
    token_count: int = 0
    source_path: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoreBreakdown(BaseModel):
    bm25: float | None = None
    dense: float | None = None
    rrf: float | None = None
    rerank: float | None = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    clause_id: str
    heading: str
    doc_title: str
    doc_type: str
    text: str
    rank: int
    scores: ScoreBreakdown


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    top_k: int = Field(default=8, ge=1, le=30)
    retriever: RetrieverName = "hybrid"
    rerank: bool = True
    generate: bool = True


class TimingBreakdown(BaseModel):
    retrieve_ms: float
    rerank_ms: float
    generate_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    mode: str
    citations: list[str]
    retrieved: list[RetrievedChunk]
    timings: TimingBreakdown
    retriever: str
    rerank: bool


class GoldItem(BaseModel):
    id: str
    question: str
    gold_answer: str
    relevant_chunk_ids: list[str]
    relevant_doc_ids: list[str]
    category: str
    difficulty: str


class EvalItemResult(BaseModel):
    id: str
    question: str
    category: str
    difficulty: str
    gold_chunk_ids: list[str]
    retrieved_ids: list[str]
    hit_at_5: bool
    hit_at_10: bool
    recall_at_5: float
    recall_at_10: float
    precision_at_5: float
    mrr: float
    ndcg_at_10: float
    answer: str
    faithfulness: float
    answer_relevance: float
    citation_precision: float
    missing_gold: list[str]


class RetrieverReport(BaseModel):
    name: str
    n: int
    hit_at_5: float
    hit_at_10: float
    recall_at_5: float
    recall_at_10: float
    precision_at_5: float
    mrr: float
    ndcg_at_10: float
    faithfulness: float
    answer_relevance: float
    citation_precision: float
    latency_ms_p50: float
    items: list[EvalItemResult]


class EvalReport(BaseModel):
    dataset_id: str
    generated_at: str
    embedding_provider: str
    rerank_provider: str
    vector_backend: str
    generate_mode: str
    by_retriever: list[RetrieverReport]
    by_category: dict[str, dict[str, float]]
    notes: list[str] = Field(default_factory=list)
