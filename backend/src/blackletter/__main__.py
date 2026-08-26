from __future__ import annotations

import argparse
import logging
import sys

from blackletter.config import get_settings
from blackletter.eval.harness import run_eval, write_report
from blackletter.generate.answer import build_generator
from blackletter.index import Index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="blackletter")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="Chunk, embed, and persist the corpus")
    p_ing.add_argument("--force", action="store_true")
    p_eval = sub.add_parser("eval", help="Run the labeled eval harness")
    p_eval.add_argument("--no-generate", action="store_true")
    sub.add_parser("serve", help="Run the FastAPI server")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()

    if args.cmd == "ingest":
        info = Index(settings).ingest(force=args.force)
        print(info)
        return 0
    if args.cmd == "eval":
        index = Index(settings)
        index.ingest(force=False)
        gen = build_generator(settings.openai_api_key, settings.openai_model)
        report = run_eval(index, gen, settings, generate=not args.no_generate)
        dest = settings.eval_dir / "latest_report.json"
        write_report(report, dest)
        write_report(report, settings.eval_dir / "sample_report.json")
        print(f"Wrote {dest}")
        for r in report.by_retriever:
            print(
                f"{r.name:16} hit@5={r.hit_at_5:.3f} recall@5={r.recall_at_5:.3f} "
                f"mrr={r.mrr:.3f} ndcg@10={r.ndcg_at_10:.3f} "
                f"faith={r.faithfulness:.3f} rel={r.answer_relevance:.3f}"
            )
        return 0
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run(
            "blackletter.api:app",
            host=settings.api_host,
            port=settings.api_port,
            reload=False,
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
