from blackletter.config import Settings
from blackletter.generate.answer import ExtractiveGenerator
from blackletter.index import Index


def test_hybrid_hash_retrieves_mfn_needle(tmp_path) -> None:
    settings = Settings(
        embedding_provider="hash",
        rerank_provider="lexical",
        vector_backend="memory",
        index_dir=tmp_path / "index",
        eval_dir=tmp_path / "eval",
    )
    index = Index(settings)
    index.ingest(force=True)
    retrieved = index.retrieve(
        "Is there a most-favored-customer term anywhere in the corpus?",
        top_k=8,
        retriever="hybrid",
        rerank=True,
    )
    ids = [r.chunk_id for r in retrieved]
    assert "side_letter_mfn::mfn" in ids


def test_extractive_cites_chunk_ids(tmp_path) -> None:
    settings = Settings(
        embedding_provider="hash",
        rerank_provider="off",
        vector_backend="memory",
        index_dir=tmp_path / "index",
    )
    index = Index(settings)
    index.ingest(force=True)
    retrieved = index.retrieve(
        "What is the aggregate liability cap in the original ACME Cloud MSA?",
        top_k=8,
        retriever="bm25",
        rerank=False,
    )
    ids = [r.chunk_id for r in retrieved]
    assert "acme_cloud_msa_2023::8.1" in ids
    answer = ExtractiveGenerator().generate(
        "What is the aggregate liability cap in the original ACME Cloud MSA?", retrieved
    )
    assert "[" in answer and "::" in answer
