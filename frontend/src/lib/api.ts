export const API_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

export type ScoreBreakdown = {
  bm25: number | null;
  dense: number | null;
  rrf: number | null;
  rerank: number | null;
};

export type RetrievedChunk = {
  chunk_id: string;
  doc_id: string;
  clause_id: string;
  heading: string;
  doc_title: string;
  doc_type: string;
  text: string;
  rank: number;
  scores: ScoreBreakdown;
};

export type QueryResponse = {
  question: string;
  answer: string;
  mode: string;
  citations: string[];
  retrieved: RetrievedChunk[];
  timings: {
    retrieve_ms: number;
    rerank_ms: number;
    generate_ms: number;
    total_ms: number;
  };
  retriever: string;
  rerank: boolean;
};

export type RetrieverReport = {
  name: string;
  n: number;
  hit_at_5: number;
  hit_at_10: number;
  recall_at_5: number;
  recall_at_10: number;
  precision_at_5: number;
  mrr: number;
  ndcg_at_10: number;
  faithfulness: number;
  answer_relevance: number;
  citation_precision: number;
  latency_ms_p50: number;
  items: Array<{
    id: string;
    question: string;
    category: string;
    difficulty: string;
    gold_chunk_ids: string[];
    retrieved_ids: string[];
    hit_at_5: boolean;
    recall_at_5: number;
    mrr: number;
  }>;
};

export type EvalReport = {
  dataset_id: string;
  generated_at: string;
  embedding_provider: string;
  rerank_provider: string;
  vector_backend: string;
  generate_mode: string;
  by_retriever: RetrieverReport[];
  by_category: Record<string, Record<string, number>>;
  notes: string[];
};

async function parse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export async function queryCorpus(body: {
  question: string;
  top_k: number;
  retriever: "bm25" | "dense" | "hybrid";
  rerank: boolean;
}): Promise<QueryResponse> {
  const res = await fetch(`${API_URL}/api/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...body, generate: true }),
  });
  return parse<QueryResponse>(res);
}

export async function fetchEvalReport(): Promise<EvalReport> {
  const res = await fetch(`${API_URL}/api/eval/report`);
  return parse<EvalReport>(res);
}

export async function runEval(generate = false): Promise<{ ok: boolean }> {
  const res = await fetch(`${API_URL}/api/eval/run?generate=${generate}`, {
    method: "POST",
  });
  return parse<{ ok: boolean }>(res);
}

export async function fetchCorpus() {
  const res = await fetch(`${API_URL}/api/corpus`);
  return parse<{
    chunks: number;
    documents: Array<{
      doc_id: string;
      title: string;
      doc_type: string;
      clauses: number;
      source_path: string;
    }>;
  }>(res);
}

export async function fetchGold() {
  const res = await fetch(`${API_URL}/api/gold`);
  return parse<{
    dataset_id: string;
    n: number;
    items: Array<{
      id: string;
      question: string;
      category: string;
      difficulty: string;
    }>;
  }>(res);
}
