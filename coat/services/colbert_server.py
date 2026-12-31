from __future__ import annotations

import argparse
from typing import Any

from pydantic import BaseModel


class RerankRequest(BaseModel):
    model: str = ""
    query: str
    documents: list[str]


def create_app(model_name: str, device: str | None = None):
    from fastapi import FastAPI
    from pylate import models, rank

    colbert = models.ColBERT(model_name_or_path=model_name, device=device)
    app = FastAPI(title="COAT PyLate ColBERT Rerank Service")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": model_name}

    def _run_rerank(req: RerankRequest) -> dict[str, Any]:
        if not req.documents:
            return {"model": model_name, "results": []}
        q_emb = colbert.encode([req.query], is_query=True)
        d_embs = colbert.encode(req.documents, is_query=False)
        doc_ids = [[i for i in range(len(req.documents))]]
        ranked = rank.rerank(
            documents_ids=doc_ids,
            queries_embeddings=q_emb,
            documents_embeddings=[d_embs],
        )[0]
        results = [
            {"index": int(item["id"]), "relevance_score": float(item["score"])}
            for item in ranked
        ]
        return {"model": model_name, "results": results}

    @app.post("/v1/rerank")
    def rerank_v1(req: RerankRequest) -> dict[str, Any]:
        return _run_rerank(req)

    @app.post("/rerank")
    def rerank_root(req: RerankRequest) -> dict[str, Any]:
        return _run_rerank(req)

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(
        description="Serve a PyLate ColBERT model on /v1/rerank for COAT rerank:colbert."
    )
    ap.add_argument(
        "--model",
        type=str,
        default="lightonai/GTE-ModernColBERT-v1",
    )
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8042)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    app = create_app(args.model, device=args.device)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
