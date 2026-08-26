from __future__ import annotations

import re
from typing import Protocol

from blackletter.models import RetrievedChunk
from blackletter.store.bm25 import tokenize

CITE_RE = re.compile(r"\[([a-z0-9_.:-]+::[a-z0-9_.:-]+)\]")

SYSTEM = """You are a contracts analyst answering questions over a private clause corpus.

Rules:
- Answer only from the retrieved clauses. If the clauses do not contain the answer, say so.
- Cite every factual claim with a clause id in square brackets, like [acme_cloud_msa_2023::8.1].
- Do not mix terms across agreements unless the question asks you to compare.
- If an amendment replaces a clause, state both the original and the current rule when that distinction is in the clauses.
- Be precise with numbers, notice periods, governing law, and caps. Quote the operative figure.
- Never invent parties, dates, or dollar amounts.
"""


class Generator(Protocol):
    mode: str

    def generate(self, question: str, retrieved: list[RetrievedChunk]) -> str: ...


def format_context(retrieved: list[RetrievedChunk]) -> str:
    blocks = []
    for r in retrieved:
        blocks.append(
            f"[{r.chunk_id}] {r.doc_title} — {r.heading} ({r.doc_type})\n{r.text}"
        )
    return "\n\n".join(blocks)


def extract_citations(answer: str) -> list[str]:
    seen: list[str] = []
    for m in CITE_RE.finditer(answer):
        cid = m.group(1)
        if cid not in seen:
            seen.append(cid)
    return seen


class ExtractiveGenerator:
    """No-LLM fallback: pull the most question-overlapping sentences and cite them."""

    mode = "extractive"

    def generate(self, question: str, retrieved: list[RetrievedChunk]) -> str:
        q = set(tokenize(question))
        scored: list[tuple[float, str, str]] = []
        for r in retrieved:
            for sent in _sentences(r.text):
                toks = set(tokenize(sent))
                if len(toks) < 6:
                    continue
                overlap = len(q & toks) / max(len(q), 1)
                scored.append((overlap, r.chunk_id, sent.strip()))
        scored.sort(key=lambda x: x[0], reverse=True)
        picked: list[tuple[str, str]] = []
        used_sents: set[str] = set()
        for score, cid, sent in scored:
            if score <= 0:
                break
            key = sent.lower()
            if key in used_sents:
                continue
            used_sents.add(key)
            picked.append((cid, sent))
            if len(picked) >= 4:
                break
        if not picked:
            return (
                "The retrieved clauses do not contain a clear extractive answer. "
                "Inspect the cited passages."
            )
        lines = [
            "Extractive answer (no LLM key configured). Operative language from retrieved clauses:"
        ]
        for cid, sent in picked:
            lines.append(f"- {sent} [{cid}]")
        return "\n".join(lines)


class OpenAIGenerator:
    mode = "openai"

    def __init__(self, api_key: str, model: str) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, question: str, retrieved: list[RetrievedChunk]) -> str:
        context = format_context(retrieved)
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{question}\n\nRetrieved clauses:\n{context}\n\n"
                        "Write a concise answer with citations."
                    ),
                },
            ],
        )
        return (resp.choices[0].message.content or "").strip()


def build_generator(api_key: str, model: str) -> Generator:
    if api_key:
        return OpenAIGenerator(api_key, model)
    return ExtractiveGenerator()


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;:])\s+", text)
    return [p.strip() for p in parts if p.strip()]
