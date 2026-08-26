"use client";

import { useMemo, useState } from "react";
import type { QueryResponse, RetrievedChunk } from "@/lib/api";

function fmt(n: number | null | undefined) {
  if (n === null || n === undefined) return "—";
  return n.toFixed(3);
}

export function Inspector({ result }: { result: QueryResponse | null }) {
  const [active, setActive] = useState<string | null>(null);
  const chunk: RetrievedChunk | undefined = useMemo(() => {
    if (!result) return undefined;
    const id = active ?? result.retrieved[0]?.chunk_id;
    return result.retrieved.find((c) => c.chunk_id === id);
  }, [result, active]);

  if (!result) {
    return (
      <aside className="panel">
        <h2>Retrieval inspector</h2>
        <p className="lede" style={{ fontSize: 15, margin: 0 }}>
          Ranked clauses with BM25, dense, RRF, and rerank scores. This is the
          part a chatbot demo hides.
        </p>
      </aside>
    );
  }

  return (
    <aside className="panel">
      <h2>Retrieval inspector</h2>
      <div className="meta-row" style={{ marginTop: 0 }}>
        <span>{result.retriever}</span>
        <span>rerank {result.rerank ? "on" : "off"}</span>
        <span>{result.timings.total_ms.toFixed(0)} ms</span>
      </div>
      <table className="rank-table">
        <thead>
          <tr>
            <th>#</th>
            <th>Clause</th>
            <th>BM25</th>
            <th>Dense</th>
            <th>RRF</th>
            <th>Rerank</th>
          </tr>
        </thead>
        <tbody>
          {result.retrieved.map((r) => (
            <tr
              key={r.chunk_id}
              data-active={chunk?.chunk_id === r.chunk_id}
              onClick={() => setActive(r.chunk_id)}
              style={{ cursor: "pointer" }}
            >
              <td>{r.rank}</td>
              <td>
                <div className="mono">{r.chunk_id}</div>
                <div style={{ color: "var(--ink-muted)" }}>{r.heading}</div>
              </td>
              <td>{fmt(r.scores.bm25)}</td>
              <td>{fmt(r.scores.dense)}</td>
              <td>{fmt(r.scores.rrf)}</td>
              <td>{fmt(r.scores.rerank)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {chunk ? (
        <div className="clause-body">
          <div className="kicker">{chunk.doc_type}</div>
          <strong>{chunk.heading}</strong>
          <p>{chunk.text}</p>
        </div>
      ) : null}
    </aside>
  );
}
