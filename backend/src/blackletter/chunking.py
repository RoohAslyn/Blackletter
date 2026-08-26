"""Legal-aware chunker: one chunk per clause heading, stable IDs from {#anchor}."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from blackletter.models import Chunk

HEADING_RE = re.compile(
    r"^(#{1,4})\s+(.+?)(?:\s+\{#([A-Za-z0-9_.-]+)\})?\s*$"
)
DOC_TYPE_RE = re.compile(r"\*\*Document type\.\*\*\s*(.+)$", re.IGNORECASE)
MAX_CHARS = 5000
OVERLAP_CHARS = 200


def _slug(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")[:48] or "section"


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    paras = re.split(r"\n{2,}", text)
    parts: list[str] = []
    buf = ""
    for p in paras:
        if buf and len(buf) + len(p) + 2 > MAX_CHARS:
            parts.append(buf.strip())
            overlap = buf[-OVERLAP_CHARS:] if len(buf) > OVERLAP_CHARS else buf
            buf = overlap + "\n\n" + p
        else:
            buf = f"{buf}\n\n{p}" if buf else p
    if buf.strip():
        parts.append(buf.strip())
    return parts or [text]


def parse_document(path: Path) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    doc_id = path.stem
    lines = raw.splitlines()

    doc_type = "unknown"
    for line in lines[:12]:
        m = DOC_TYPE_RE.search(line)
        if m:
            doc_type = m.group(1).strip()
            break

    sections: list[tuple[str, str, str]] = []  # clause_id, heading, body
    current_id = "preamble"
    current_heading = path.stem.replace("_", " ")
    body_lines: list[str] = []

    def flush() -> None:
        text = "\n".join(body_lines).strip()
        if not text:
            return
        sections.append((current_id, current_heading, text))

    for line in lines:
        hm = HEADING_RE.match(line)
        if hm:
            flush()
            heading_text = hm.group(2).strip()
            current_heading = heading_text
            current_id = hm.group(3) or _slug(heading_text)
            body_lines = []
        else:
            body_lines.append(line)
    flush()

    doc_title = sections[0][1] if sections else doc_id
    chunks: list[Chunk] = []
    for clause_id, heading, body in sections:
        pieces = _split_long(body) if body else [""]
        multi = len(pieces) > 1
        for i, piece in enumerate(pieces):
            cid = f"{doc_id}::{clause_id}" + (f"::p{i}" if multi else "")
            indexed = (
                f"Document: {doc_title}. Type: {doc_type}. Clause {clause_id}: {heading}.\n\n"
                f"{piece}".strip()
            )
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=doc_id,
                    clause_id=clause_id,
                    heading=heading,
                    doc_title=doc_title,
                    doc_type=doc_type,
                    text=piece.strip(),
                    indexed_text=indexed,
                    token_count=_word_count(piece),
                    source_path=str(path),
                    metadata={"part": i, "parts": len(pieces)},
                )
            )
    return chunks


def load_corpus(corpus_dir: Path) -> list[Chunk]:
    paths = sorted(corpus_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No markdown contracts in {corpus_dir}")
    chunks: list[Chunk] = []
    for path in paths:
        chunks.extend(parse_document(path))
    return chunks


def corpus_fingerprint(corpus_dir: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(corpus_dir.glob("*.md")):
        h.update(path.name.encode())
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()
