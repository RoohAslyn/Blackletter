"use client";

import { useEffect, useState } from "react";
import { fetchCorpus } from "@/lib/api";

type Doc = {
  doc_id: string;
  title: string;
  doc_type: string;
  clauses: number;
  source_path: string;
};

export default function CorpusPage() {
  const [docs, setDocs] = useState<Doc[]>([]);
  const [chunks, setChunks] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchCorpus()
      .then((r) => {
        setDocs(r.documents);
        setChunks(r.chunks);
      })
      .catch((e) => setError(e instanceof Error ? e.message : "Failed"));
  }, []);

  return (
    <main className="shell">
      <p className="kicker" style={{ marginTop: 36 }}>
        Ten documents · conflicting forms on purpose
      </p>
      <h1
        className="serif"
        style={{ fontSize: 42, fontWeight: 500, letterSpacing: "-0.03em", margin: "0 0 10px" }}
      >
        A corpus that will punish lazy retrieval.
      </h1>
      <p className="lede">
        Two NDAs, opposite residuals clauses. An MSA and an amendment that
        replaces the liability cap. A side-letter MFN that is not referenced in
        the MSA body. Hexagon paper that looks like ACME paper until you read
        the numbers. {chunks ? `${chunks} clauses indexed.` : ""}
      </p>
      {error ? <p className="err">{error}</p> : null}
      <ul className="doc-list">
        {docs.map((d) => (
          <li key={d.doc_id}>
            <div>
              <div className="serif" style={{ fontSize: 20 }}>
                {d.title}
              </div>
              <small>
                {d.doc_type} · {d.source_path}
              </small>
            </div>
            <div className="mono" style={{ color: "var(--ink-muted)" }}>
              {d.clauses} clauses
              <div>{d.doc_id}</div>
            </div>
          </li>
        ))}
      </ul>
    </main>
  );
}
