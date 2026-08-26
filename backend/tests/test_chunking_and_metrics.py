from pathlib import Path

from blackletter.chunking import load_corpus, parse_document
from blackletter.eval.harness import load_gold
from blackletter.eval.metrics import hit_at_k, mrr, ndcg_at_k, recall_at_k, token_f1
from blackletter.retrieve.hybrid import rrf_fuse
from blackletter.store.bm25 import BM25Index

BACKEND = Path(__file__).resolve().parents[1]
CORPUS = BACKEND / "data" / "corpus"
GOLD = BACKEND / "data" / "gold" / "eval_set.json"


def test_clause_ids_are_stable_and_cover_gold() -> None:
    chunks = load_corpus(CORPUS)
    ids = {c.chunk_id for c in chunks}
    assert "acme_cloud_msa_2023::8.1" in ids
    assert "acme_cloud_msa_amendment_1::replace-8.1" in ids
    assert "globex_mutual_nda::no-residuals" in ids
    assert "side_letter_mfn::mfn" in ids
    _, gold = load_gold(GOLD)
    missing: list[str] = []
    for item in gold:
        for cid in item.relevant_chunk_ids:
            if cid not in ids:
                missing.append(cid)
    assert missing == [], missing


def test_amendment_is_a_separate_document() -> None:
    msa = parse_document(CORPUS / "acme_cloud_msa_2023.md")
    amd = parse_document(CORPUS / "acme_cloud_msa_amendment_1.md")
    msa_cap = next(c for c in msa if c.chunk_id.endswith("::8.1"))
    amd_cap = next(c for c in amd if c.clause_id == "replace-8.1")
    assert "TWELVE" in msa_cap.text.upper()
    assert "TWENTY-FOUR" in amd_cap.text.upper()


def test_rrf_promotes_agreement_between_lists() -> None:
    bm25 = [(0, 10.0), (1, 9.0), (2, 8.0)]
    dense = [(2, 0.9), (3, 0.8), (0, 0.7)]
    fused = rrf_fuse(bm25, dense, k=60)
    # 0 and 2 appear in both lists; 2 is rank 3 lexical / rank 1 dense
    top_ids = [i for i, _ in fused[:2]]
    assert 0 in top_ids or 2 in top_ids


def test_metrics_perfect_ranking() -> None:
    retrieved = ["a::1", "b::2", "c::3"]
    relevant = {"a::1"}
    assert hit_at_k(retrieved, relevant, 1)
    assert recall_at_k(retrieved, relevant, 1) == 1.0
    assert mrr(retrieved, relevant) == 1.0
    assert ndcg_at_k(retrieved, relevant, 10) == 1.0


def test_token_f1_identity() -> None:
    assert token_f1("twelve months fees", "twelve months fees") == 1.0
    assert token_f1("unrelated", "liability cap") < 0.2


def test_bm25_finds_dpa_breach_window() -> None:
    chunks = load_corpus(CORPUS)
    index = BM25Index()
    index.build(chunks)
    hits = index.search("How quickly must ACME notify of a Security Incident seventy-two hours", k=5)
    ids = [chunks[i].chunk_id for i, _ in hits]
    assert "vendor_dpa_acme::breach" in ids


def test_bm25_separates_globex_residuals_trap() -> None:
    chunks = load_corpus(CORPUS)
    index = BM25Index()
    index.build(chunks)
    hits = index.search(
        "Does the Globex mutual NDA allow use of confidential information retained in unaided memory?",
        k=8,
    )
    ids = [chunks[i].chunk_id for i, _ in hits]
    assert "globex_mutual_nda::no-residuals" in ids
