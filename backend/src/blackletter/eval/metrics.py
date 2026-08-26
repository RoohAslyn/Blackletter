"""Retrieval + generation metrics. No LLM-as-judge required."""

from __future__ import annotations

import math
import re

from blackletter.generate.answer import CITE_RE
from blackletter.store.bm25 import tokenize

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def expand_id(cid: str) -> set[str]:
    """Treat split parts (id::p0) as matching the parent gold id."""
    out = {cid}
    parts = cid.split("::")
    if len(parts) >= 2:
        out.add("::".join(parts[:2]))
    return out


def _matched_gold(retrieved: list[str], relevant: set[str], k: int) -> set[str]:
    pool: set[str] = set()
    for cid in retrieved[:k]:
        pool |= expand_id(cid)
    hit: set[str] = set()
    for g in relevant:
        if expand_id(g) & pool:
            hit.add(g)
    return hit


def token_f1(pred: str, gold: str) -> float:
    p = tokenize(pred)
    g = tokenize(gold)
    if not p or not g:
        return 0.0
    pc: dict[str, int] = {}
    gc: dict[str, int] = {}
    for t in p:
        pc[t] = pc.get(t, 0) + 1
    for t in g:
        gc[t] = gc.get(t, 0) + 1
    overlap = sum(min(pc[t], gc[t]) for t in pc if t in gc)
    if overlap == 0:
        return 0.0
    prec = overlap / max(len(p), 1)
    rec = overlap / max(len(g), 1)
    return 2 * prec * rec / (prec + rec)


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    return len(_matched_gold(retrieved, relevant, k)) / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = 0
    for cid in top:
        if any(expand_id(cid) & expand_id(g) for g in relevant):
            hits += 1
    return hits / len(top)


def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> bool:
    if not relevant:
        return True
    return len(_matched_gold(retrieved, relevant, k)) > 0


def mrr(retrieved: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 1.0
    for i, cid in enumerate(retrieved, start=1):
        if any(expand_id(cid) & expand_id(g) for g in relevant):
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    dcg = 0.0
    for i, cid in enumerate(retrieved[:k], start=1):
        if any(expand_id(cid) & expand_id(g) for g in relevant):
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def faithfulness(answer: str, context_texts: list[str]) -> float:
    body = CITE_RE.sub(" ", answer)
    sents = [s.strip() for s in _SENT_SPLIT.split(body) if len(tokenize(s)) >= 5]
    if not sents:
        return 1.0 if context_texts else 0.0
    ctx = " ".join(context_texts)
    supported = 0
    for sent in sents:
        if token_f1(sent, ctx) >= 0.18 or _containment(sent, ctx) >= 0.45:
            supported += 1
    return supported / len(sents)


def _containment(sent: str, ctx: str) -> float:
    st = tokenize(sent)
    ct = set(tokenize(ctx))
    if not st:
        return 0.0
    return sum(1 for t in st if t in ct) / len(st)


def answer_relevance(answer: str, gold_answer: str) -> float:
    return token_f1(answer, gold_answer)


def citation_precision(answer: str, retrieved_ids: list[str]) -> float:
    cited = CITE_RE.findall(answer)
    if not cited:
        return 0.0
    ok = 0
    for c in cited:
        if any(expand_id(c) & expand_id(r) for r in retrieved_ids):
            ok += 1
    return ok / len(cited)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return xs[int(k)]
    return xs[f] * (c - k) + xs[c] * (k - f)
