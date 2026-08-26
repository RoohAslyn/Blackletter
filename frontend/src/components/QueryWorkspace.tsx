"use client";

import { FormEvent, useEffect, useState } from "react";
import { fetchGold, queryCorpus, type QueryResponse } from "@/lib/api";
import { Inspector } from "./Inspector";

const FALLBACK_PROMPTS = [
  "After Amendment No. 1, what liability cap applies to ACME–Contoso?",
  "Does the Globex NDA allow residuals / unaided memory?",
  "Is there a most-favored-customer term anywhere in the corpus?",
];

function renderAnswer(text: string, onCite: (id: string) => void) {
  const parts = text.split(/(\[[a-z0-9_.:-]+::[a-z0-9_.:-]+\])/gi);
  return parts.map((p, i) => {
    const m = p.match(/^\[([a-z0-9_.:-]+::[a-z0-9_.:-]+)\]$/i);
    if (!m) return <span key={i}>{p}</span>;
    return (
      <button key={i} type="button" className="cite" onClick={() => onCite(m[1])}>
        {m[1]}
      </button>
    );
  });
}

export function QueryWorkspace() {
  const [question, setQuestion] = useState(FALLBACK_PROMPTS[0]);
  const [retriever, setRetriever] = useState<"hybrid" | "bm25" | "dense">("hybrid");
  const [rerank, setRerank] = useState(true);
  const [topK, setTopK] = useState(8);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [prompts, setPrompts] = useState(FALLBACK_PROMPTS);

  useEffect(() => {
    fetchGold()
      .then((g) => {
        const picks = ["q02", "q08", "q15", "q13", "q11"]
          .map((id) => g.items.find((x) => x.id === id)?.question)
          .filter((x): x is string => Boolean(x));
        if (picks.length) setPrompts(picks);
      })
      .catch(() => undefined);
  }, []);

  async function onSubmit(e?: FormEvent) {
    e?.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res = await queryCorpus({
        question,
        top_k: topK,
        retriever,
        rerank,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="grid-2">
      <section className="panel">
        <h2>Ask the corpus</h2>
        <form onSubmit={onSubmit}>
          <div className="controls">
            <div>
              <label className="tiny">Retriever</label>
              <select
                value={retriever}
                onChange={(e) =>
                  setRetriever(e.target.value as "hybrid" | "bm25" | "dense")
                }
              >
                <option value="hybrid">hybrid (RRF)</option>
                <option value="bm25">BM25</option>
                <option value="dense">dense</option>
              </select>
            </div>
            <div>
              <label className="tiny">Rerank</label>
              <select
                value={rerank ? "on" : "off"}
                onChange={(e) => setRerank(e.target.value === "on")}
              >
                <option value="on">on</option>
                <option value="off">off</option>
              </select>
            </div>
            <div>
              <label className="tiny">Top-k</label>
              <input
                type="number"
                min={3}
                max={20}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
              />
            </div>
          </div>
          <div className="ask">
            <textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a question the contracts can answer…"
            />
            <button type="submit" disabled={loading || question.trim().length < 3}>
              {loading ? "Retrieving…" : "Run"}
            </button>
          </div>
        </form>
        <div className="chips">
          {prompts.map((p) => (
            <button
              key={p}
              type="button"
              className="chip"
              onClick={() => {
                setQuestion(p);
              }}
            >
              {p}
            </button>
          ))}
        </div>
        {error ? <p className="err">{error}</p> : null}
        {result ? (
          <div style={{ marginTop: 22 }}>
            <div className="kicker">{result.mode} answer</div>
            <div className="answer">{renderAnswer(result.answer, () => undefined)}</div>
            <div className="meta-row">
              <span>retrieve {result.timings.retrieve_ms.toFixed(0)} ms</span>
              <span>rerank {result.timings.rerank_ms.toFixed(0)} ms</span>
              <span>generate {result.timings.generate_ms.toFixed(0)} ms</span>
            </div>
          </div>
        ) : null}
      </section>
      <Inspector result={result} />
    </div>
  );
}
