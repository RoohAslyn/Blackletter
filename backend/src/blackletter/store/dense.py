from __future__ import annotations

from typing import Protocol

import numpy as np

from blackletter.models import Chunk


class DenseIndex(Protocol):
    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]: ...


class MemoryDenseIndex:
    def __init__(self) -> None:
        self._matrix: np.ndarray | None = None

    def build(self, embeddings: np.ndarray) -> None:
        if embeddings.size == 0:
            self._matrix = np.zeros((0, 1), dtype=np.float32)
            return
        mat = embeddings.astype(np.float32, copy=True)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        zero = norms[:, 0] == 0
        norms[zero] = 1.0
        mat = mat / norms
        mat[zero] = 0.0
        self._matrix = mat

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self._matrix is None or self._matrix.shape[0] == 0:
            return []
        q = np.nan_to_num(query_vec.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        n = float(np.linalg.norm(q))
        if n > 0:
            q = q / n
        matrix = np.nan_to_num(self._matrix.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            sims = np.nan_to_num(matrix @ q, nan=-1.0, posinf=-1.0, neginf=-1.0)
        k = min(k, sims.shape[0])
        if k <= 0:
            return []
        if k >= sims.shape[0]:
            idx = np.argsort(-sims)
        else:
            part = np.argpartition(-sims, kth=k - 1)[:k]
            idx = part[np.argsort(-sims[part])]
        return [(int(i), float(sims[i])) for i in idx]


class QdrantDenseIndex:
    """Optional Qdrant backend. Vectors are also kept locally for persistence."""

    def __init__(self, url: str, collection: str, dim: int) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.http.models import Distance, VectorParams

        self.client = QdrantClient(url=url)
        self.collection = collection
        self._local = MemoryDenseIndex()
        existing = [c.name for c in self.client.get_collections().collections]
        if collection not in existing:
            self.client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def build(self, embeddings: np.ndarray, chunks: list[Chunk]) -> None:
        from qdrant_client.http.models import PointStruct

        self._local.build(embeddings)
        points = [
            PointStruct(
                id=i,
                vector=embeddings[i].tolist(),
                payload={"chunk_id": chunks[i].chunk_id, "doc_id": chunks[i].doc_id},
            )
            for i in range(len(chunks))
        ]
        if points:
            self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        return self._local.search(query_vec, k)
