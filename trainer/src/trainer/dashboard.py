"""McRLTrainer dashboard — FastAPI + JSONL tail, serves the milestone-enabled UI.

Local bind 127.0.0.1 by default; LAN binding requires --token. Token is never logged.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

app = FastAPI(title="McRLTrainer dashboard", docs_url=None, redoc_url=None)

RUN_DIR = pathlib.Path("runs/m0")
HTML = pathlib.Path(__file__).resolve().parents[2] / "dashboard" / "index.html"


def tail_jsonl(path: pathlib.Path, limit: int = 50) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HTML, media_type="text/html")


@app.get("/api/runtime")
def runtime() -> JSONResponse:
    probes = tail_jsonl(RUN_DIR / "sys_metrics.jsonl", 1)
    bench = tail_jsonl(RUN_DIR / "bench_metrics.jsonl", 1)
    return JSONResponse({"probe": probes[-1] if probes else None, "benchmark": bench[-1] if bench else None})


@app.get("/api/milestones")
def milestones() -> JSONResponse:
    return JSONResponse(tail_jsonl(RUN_DIR / "milestones.jsonl", 100))


@app.get("/api/metrics")
def metrics() -> JSONResponse:
    return JSONResponse(tail_jsonl(RUN_DIR / "train_metrics.jsonl", 100))


def main() -> None:
    global RUN_DIR, HTML  # noqa: PLW0603
    parser = argparse.ArgumentParser(description="McRLTrainer dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--run-dir", default=str(RUN_DIR))
    parser.add_argument("--token", default=None, help="required when binding outside 127.0.0.1")
    args = parser.parse_args()

    RUN_DIR = pathlib.Path(args.run_dir)
    if args.host not in ("127.0.0.1", "localhost") and not args.token:
        raise SystemExit("LAN binding requires --token")

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
