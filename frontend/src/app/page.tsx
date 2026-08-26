import { QueryWorkspace } from "@/components/QueryWorkspace";

export default function HomePage() {
  return (
    <main className="shell">
      <p className="kicker" style={{ marginTop: 36 }}>
        Legal corpus · hybrid retrieval · labeled eval
      </p>
      <h1 className="serif" style={{ fontSize: 42, fontWeight: 500, letterSpacing: "-0.03em", margin: "0 0 10px" }}>
        Clause retrieval is the product.
      </h1>
      <p className="lede">
        Blackletter indexes a messy commercial-contract set — MSAs, an amendment
        that silently replaces a cap, two NDAs with opposite residuals terms, a
        DPA, a side letter nobody put in the table of contents. Toggle BM25,
        dense, and hybrid+rerank. Then score it on the gold set.
      </p>
      <QueryWorkspace />
    </main>
  );
}
