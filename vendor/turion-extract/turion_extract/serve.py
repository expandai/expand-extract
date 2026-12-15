"""`POST /v1/extract` server in the Extract Index format.

    python -m turion_extract.serve --model runs/alpha/final --port 8030

Requests are served one at a time per GPU. Set TURION_EXTRACT_API_KEY to require
`Authorization: Bearer <key>`.
"""
from __future__ import annotations

import argparse
import logging
import os
import threading
import time

from .predict import BadRequest, Extractor, TooLong

log = logging.getLogger("turion_extract.serve")


def create_app(ext: Extractor):
    from fastapi import FastAPI, Header, HTTPException, Request

    app = FastAPI(title="turion-extract")
    lock = threading.Lock()
    key = os.environ.get("TURION_EXTRACT_API_KEY")

    @app.get("/health")
    def health():
        return {"ok": True, "model": ext.name}

    @app.post("/v1/extract")
    async def extract(request: Request, authorization: str | None = Header(default=None)):
        if key and authorization != f"Bearer {key}":
            raise HTTPException(401, "bad or missing API key")
        body = await request.json()
        t0 = time.time()
        try:
            with lock:
                resp = ext.extract(body)
        except BadRequest as e:
            raise HTTPException(400, str(e))
        except TooLong as e:
            raise HTTPException(413, str(e))
        resp["latency_ms"] = round((time.time() - t0) * 1000, 1)
        return resp

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8030)
    ap.add_argument("--max-len", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ext = Extractor.from_dir(args.model, max_len=args.max_len)
    import uvicorn

    uvicorn.run(create_app(ext), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
