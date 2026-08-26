from __future__ import annotations

from blackletter.models import Chunk


class IdentityReranker:
    def score(self, query: str, texts: list[str]) -> list[float]:
        return [0.0] * len(texts)


class LexicalReranker:
    """Overlap reranker for tests / no-model runs. Not a cross-encoder."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        from blackletter.store.bm25 import tokenize

        q = set(tokenize(query))
        out: list[float] = []
        for t in texts:
            toks = tokenize(t)
            if not toks:
                out.append(0.0)
                continue
            out.append(len(q & set(toks)) / (len(q) ** 0.5))
        return out


class LocalCrossEncoder:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        pairs = [(query, t) for t in texts]
        scores = self.model.predict(pairs, batch_size=16, show_progress_bar=False)
        return [float(s) for s in scores]


class CohereReranker:
    def __init__(self, api_key: str, model: str = "rerank-english-v3.0") -> None:
        import cohere

        self.client = cohere.Client(api_key)
        self.model = model

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        resp = self.client.rerank(
            model=self.model, query=query, documents=texts, top_n=len(texts)
        )
        scores = [0.0] * len(texts)
        for r in resp.results:
            scores[r.index] = float(r.relevance_score)
        return scores


def build_reranker(provider: str, model_name: str, cohere_key: str):
    if provider in {"off", "none", "false"}:
        return IdentityReranker()
    if provider in {"lexical", "hash"}:
        return LexicalReranker()
    if provider == "cohere":
        if not cohere_key:
            raise RuntimeError("RERANK_PROVIDER=cohere requires COHERE_API_KEY")
        return CohereReranker(cohere_key)
    return LocalCrossEncoder(model_name)


def rerank_indices(
    query: str,
    chunks: list[Chunk],
    ranked: list[tuple[int, float]],
    reranker,
    keep: int,
) -> tuple[list[tuple[int, float]], dict[int, float]]:
    subset = ranked[:keep]
    if not subset:
        return [], {}
    texts = [chunks[i].indexed_text for i, _ in subset]
    raw = reranker.score(query, texts)
    scored = [(subset[j][0], float(raw[j])) for j in range(len(subset))]
    scored.sort(key=lambda x: x[1], reverse=True)
    mapping = {idx: score for idx, score in scored}
    return scored, mapping
