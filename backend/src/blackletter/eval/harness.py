from __future__ import annotations

import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from blackletter.config import Settings
from blackletter.eval.metrics import (
    answer_relevance,
    citation_precision,
    faithfulness,
    hit_at_k,
    mrr,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
)
from blackletter.generate.answer import Generator
from blackletter.index import Index
from blackletter.models import (
    EvalItemResult,
    EvalReport,
    GoldItem,
    RetrieverReport,
)


def load_gold(path: Path) -> tuple[str, list[GoldItem]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = [GoldItem.model_validate(x) for x in raw["items"]]
    return raw["dataset_id"], items


def run_eval(
    index: Index,
    generator: Generator,
    settings: Settings,
    *,
    retrievers: list[tuple[str, bool]] | None = None,
    generate: bool = True,
) -> EvalReport:
    dataset_id, gold = load_gold(settings.gold_path)
    known = {c.chunk_id for c in index.chunks}
    retrievers = retrievers or [
        ("bm25", False),
        ("dense", False),
        ("hybrid", False),
        ("hybrid", True),
    ]
    reports: list[RetrieverReport] = []
    primary_items: list[EvalItemResult] = []

    for name, use_rerank in retrievers:
        label = f"{name}+rerank" if use_rerank else name
        item_rows: list[EvalItemResult] = []
        latencies: list[float] = []
        for g in gold:
            t0 = time.perf_counter()
            retrieved = index.retrieve(
                g.question, top_k=10, retriever=name, rerank=use_rerank
            )
            latencies.append((time.perf_counter() - t0) * 1000)
            ids = [r.chunk_id for r in retrieved]
            relevant = set(g.relevant_chunk_ids)
            missing = [cid for cid in g.relevant_chunk_ids if cid not in known]
            answer = ""
            faith = 0.0
            rel = 0.0
            cite_p = 0.0
            if generate:
                answer = generator.generate(g.question, retrieved[: settings.default_top_k])
                ctx = [r.text for r in retrieved[: settings.default_top_k]]
                faith = faithfulness(answer, ctx)
                rel = answer_relevance(answer, g.gold_answer)
                cite_p = citation_precision(answer, ids[: settings.default_top_k])
            row = EvalItemResult(
                id=g.id,
                question=g.question,
                category=g.category,
                difficulty=g.difficulty,
                gold_chunk_ids=g.relevant_chunk_ids,
                retrieved_ids=ids,
                hit_at_5=hit_at_k(ids, relevant, 5),
                hit_at_10=hit_at_k(ids, relevant, 10),
                recall_at_5=recall_at_k(ids, relevant, 5),
                recall_at_10=recall_at_k(ids, relevant, 10),
                precision_at_5=precision_at_k(ids, relevant, 5),
                mrr=mrr(ids, relevant),
                ndcg_at_10=ndcg_at_k(ids, relevant, 10),
                answer=answer,
                faithfulness=faith,
                answer_relevance=rel,
                citation_precision=cite_p,
                missing_gold=missing,
            )
            item_rows.append(row)
        report = _aggregate(label, item_rows, latencies)
        reports.append(report)
        if name == "hybrid" and use_rerank:
            primary_items = item_rows

    by_cat: dict[str, dict[str, float]] = {}
    if primary_items:
        cats = sorted({r.category for r in primary_items})
        for cat in cats:
            subset = [r for r in primary_items if r.category == cat]
            by_cat[cat] = {
                "n": float(len(subset)),
                "hit_at_5": _mean(subset, "hit_at_5"),
                "recall_at_5": _mean(subset, "recall_at_5"),
                "mrr": _mean(subset, "mrr"),
                "faithfulness": _mean(subset, "faithfulness"),
                "answer_relevance": _mean(subset, "answer_relevance"),
            }

    notes = [
        "Retrieval metrics are computed against hand-labeled clause ids.",
        "Faithfulness is lexical support of answer sentences against retrieved context (no LLM judge).",
        "Answer relevance is token F1 vs the gold answer — a lower bound on semantic quality.",
        f"Generation mode: {generator.mode}.",
    ]
    unmatched = [r.missing_gold for r in (primary_items or reports[-1].items) if r.missing_gold]
    if unmatched:
        notes.append(f"Gold ids missing from index: {unmatched}")

    return EvalReport(
        dataset_id=dataset_id,
        generated_at=datetime.now(timezone.utc).isoformat(),
        embedding_provider=settings.embedding_provider,
        rerank_provider=settings.rerank_provider if any(r[1] for r in retrievers) else "off",
        vector_backend=settings.vector_backend,
        generate_mode=generator.mode if generate else "retrieval_only",
        by_retriever=reports,
        by_category=by_cat,
        notes=notes,
    )


def _mean(rows: list[EvalItemResult], field: str) -> float:
    vals = []
    for r in rows:
        v = getattr(r, field)
        vals.append(float(v) if not isinstance(v, bool) else (1.0 if v else 0.0))
    return statistics.fmean(vals) if vals else 0.0


def _aggregate(name: str, rows: list[EvalItemResult], latencies: list[float]) -> RetrieverReport:
    return RetrieverReport(
        name=name,
        n=len(rows),
        hit_at_5=_mean(rows, "hit_at_5"),
        hit_at_10=_mean(rows, "hit_at_10"),
        recall_at_5=_mean(rows, "recall_at_5"),
        recall_at_10=_mean(rows, "recall_at_10"),
        precision_at_5=_mean(rows, "precision_at_5"),
        mrr=_mean(rows, "mrr"),
        ndcg_at_10=_mean(rows, "ndcg_at_10"),
        faithfulness=_mean(rows, "faithfulness"),
        answer_relevance=_mean(rows, "answer_relevance"),
        citation_precision=_mean(rows, "citation_precision"),
        latency_ms_p50=percentile(latencies, 0.5),
        items=rows,
    )


def write_report(report: EvalReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
