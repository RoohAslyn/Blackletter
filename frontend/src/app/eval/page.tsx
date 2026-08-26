"use client";

import { useEffect, useState } from "react";
import { fetchEvalReport, runEval, type EvalReport } from "@/lib/api";

function pct(n: number) {
  return `${(n * 100).toFixed(1)}%`;
}

export default function EvalPage() {
  const [report, setReport] = useState<EvalReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);

  function load() {
    fetchEvalReport()
      .then(setReport)
      .catch((e) => setError(e instanceof Error ? e.message : "No report"));
  }

  useEffect(() => {
    load();
  }, []);

  const primary = report?.by_retriever.find((r) => r.name === "hybrid+rerank")
    ?? report?.by_retriever.at(-1);
  const misses = primary?.items.filter((i) => !i.hit_at_5) ?? [];

  return (
    <main className="shell">
      <p className="kicker" style={{ marginTop: 36 }}>
        Hand-labeled gold set · 30 questions
      </p>
      <h1
        className="serif"
        style={{ fontSize: 42, fontWeight: 500, letterSpacing: "-0.03em", margin: "0 0 10px" }}
      >
        Ablation, not anecdotes.
      </h1>
      <p className="lede">
        Same questions, four retrievers. Hit@5 / Recall@5 / MRR / nDCG@10 on
        clause IDs labeled against the source text. Faithfulness and answer
        relevance are computed when generation is enabled.
      </p>

      <div style={{ marginTop: 18, display: "flex", gap: 8 }}>
        <button
          className="btn"
          disabled={running}
          onClick={async () => {
            setRunning(true);
            setError(null);
            try {
              await runEval(false);
              await load();
            } catch (e) {
              setError(e instanceof Error ? e.message : "Eval failed");
            } finally {
              setRunning(false);
            }
          }}
        >
          {running ? "Running…" : "Run retrieval eval"}
        </button>
        <button className="btn ghost" onClick={load}>
          Reload report
        </button>
      </div>
      {error ? <p className="err">{error}</p> : null}

      {primary ? (
        <div className="metrics">
          <div className="metric">
            <b>{pct(primary.hit_at_5)}</b>
            <span>Hit@5 · {primary.name}</span>
          </div>
          <div className="metric">
            <b>{pct(primary.recall_at_5)}</b>
            <span>Recall@5</span>
          </div>
          <div className="metric">
            <b>{primary.mrr.toFixed(3)}</b>
            <span>MRR</span>
          </div>
          <div className="metric">
            <b>{primary.ndcg_at_10.toFixed(3)}</b>
            <span>nDCG@10</span>
          </div>
          <div className="metric">
            <b>{primary.latency_ms_p50.toFixed(0)} ms</b>
            <span>p50 retrieve</span>
          </div>
        </div>
      ) : null}

      {report ? (
        <>
          <p className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>
            {report.dataset_id} · embed {report.embedding_provider} · rerank{" "}
            {report.rerank_provider} · {new Date(report.generated_at).toUTCString()}
          </p>
          <table className="ablation">
            <thead>
              <tr>
                <th>Retriever</th>
                <th>Hit@5</th>
                <th>Hit@10</th>
                <th>Recall@5</th>
                <th>MRR</th>
                <th>nDCG@10</th>
                <th>Faithful</th>
                <th>Ans. rel</th>
              </tr>
            </thead>
            <tbody>
              {report.by_retriever.map((r) => (
                <tr key={r.name}>
                  <td className="mono">{r.name}</td>
                  <td>{pct(r.hit_at_5)}</td>
                  <td>{pct(r.hit_at_10)}</td>
                  <td>{pct(r.recall_at_5)}</td>
                  <td>{r.mrr.toFixed(3)}</td>
                  <td>{r.ndcg_at_10.toFixed(3)}</td>
                  <td>{pct(r.faithfulness)}</td>
                  <td>{pct(r.answer_relevance)}</td>
                </tr>
              ))}
            </tbody>
          </table>

          {Object.keys(report.by_category).length > 0 ? (
            <>
              <h2 className="serif" style={{ marginTop: 36, fontWeight: 500 }}>
                Hybrid+rerank by category
              </h2>
              <table className="ablation">
                <thead>
                  <tr>
                    <th>Category</th>
                    <th>n</th>
                    <th>Hit@5</th>
                    <th>Recall@5</th>
                    <th>MRR</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(report.by_category).map(([cat, row]) => (
                    <tr key={cat}>
                      <td>{cat}</td>
                      <td>{row.n}</td>
                      <td>{pct(row.hit_at_5)}</td>
                      <td>{pct(row.recall_at_5)}</td>
                      <td>{row.mrr.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : null}

          {misses.length > 0 ? (
            <>
              <h2 className="serif" style={{ marginTop: 36, fontWeight: 500 }}>
                Misses at 5
              </h2>
              <table className="ablation">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Question</th>
                    <th>Gold clauses</th>
                    <th>Top retrieved</th>
                  </tr>
                </thead>
                <tbody>
                  {misses.map((m) => (
                    <tr key={m.id}>
                      <td className="mono">{m.id}</td>
                      <td style={{ textAlign: "left" }}>{m.question}</td>
                      <td className="mono fail" style={{ textAlign: "left" }}>
                        {m.gold_chunk_ids.join(", ")}
                      </td>
                      <td className="mono" style={{ textAlign: "left" }}>
                        {m.retrieved_ids.slice(0, 3).join(", ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : null}

          <ul style={{ color: "var(--ink-muted)", fontSize: 14, marginTop: 28 }}>
            {report.notes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        </>
      ) : (
        <p className="lede" style={{ marginTop: 24 }}>
          No report on disk yet. Start the API, then run retrieval eval.
        </p>
      )}
    </main>
  );
}
