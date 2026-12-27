"""McRLTrainer dashboard — mockup-based UI with real data, replay download, stop button.

Uses the design from docs/design/dashboard-mockup.html with live data from JSONL files.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from starlette.requests import Request

app = FastAPI(title="McRLTrainer", docs_url=None, redoc_url=None)

RUN_DIR = pathlib.Path("runs/sword_v1")
ENGINE_RUN = pathlib.Path("engine/run")
STOP_FLAG = pathlib.Path("stop_flag")
TOKEN = ""
HTML_PATH = pathlib.Path(__file__).resolve().parents[2] / "dashboard" / "index.html"


def check_token(request: Request) -> None:
    global TOKEN
    if TOKEN and request.query_params.get("token") != TOKEN:
        raise HTTPException(403, "Invalid token")


def tail_jsonl(path: pathlib.Path, limit: int = 100) -> list[dict[str, Any]]:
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
def index(request: Request) -> FileResponse:
    check_token(request)
    return FileResponse(HTML_PATH, media_type="text/html")


@app.get("/api/runtime")
def runtime(request: Request) -> JSONResponse:
    check_token(request)
    probes = tail_jsonl(RUN_DIR / "sys_metrics.jsonl", 1)
    bench = tail_jsonl(RUN_DIR / "bench_metrics.jsonl", 1)
    return JSONResponse({"probe": probes[-1] if probes else None, "benchmark": bench[-1] if bench else None})


@app.get("/api/milestones")
def milestones(request: Request) -> JSONResponse:
    check_token(request)
    # Check both possible locations
    for p in [ENGINE_RUN / "run" / "milestones.jsonl", RUN_DIR / "milestones.jsonl"]:
        if p.is_file():
            return JSONResponse(tail_jsonl(p, 100))
    return JSONResponse([])


@app.get("/api/metrics")
def metrics(request: Request) -> JSONResponse:
    check_token(request)
    return JSONResponse(tail_jsonl(RUN_DIR / "train_metrics.jsonl", 100))


@app.get("/api/replays")
def replays(request: Request) -> JSONResponse:
    check_token(request)
    replay_files = []
    for d in [ENGINE_RUN / "replays", RUN_DIR / "replays"]:
        if d.is_dir():
            for f in sorted(d.glob("*.mcpr"), key=lambda x: x.stat().st_mtime, reverse=True):
                replay_files.append({"name": f.name, "size": f.stat().st_size, "path": str(f)})
    return JSONResponse(replay_files[:20])


@app.get("/api/replay/{name}")
def download_replay(name: str, request: Request) -> FileResponse:
    check_token(request)
    for d in [ENGINE_RUN / "replays", RUN_DIR / "replays"]:
        f = d / name
        if f.is_file() and f.suffix == ".mcpr":
            return FileResponse(f, filename=name, media_type="application/gzip")
    raise HTTPException(404, "Replay not found")


@app.post("/api/save_replay")
def save_replay(request: Request) -> JSONResponse:
    """Copies the latest .mcpr from the engine to the run_dir/replays for user download."""
    check_token(request)
    src_dir = ENGINE_RUN / "replays"
    dst_dir = RUN_DIR / "replays"
    dst_dir.mkdir(parents=True, exist_ok=True)
    if src_dir.is_dir():
        for f in src_dir.glob("*.mcpr"):
            shutil.copy2(f, dst_dir / f.name)
    return JSONResponse({"saved": len(list(dst_dir.glob("*.mcpr")))})


@app.post("/api/stop")
def stop_training(request: Request) -> JSONResponse:
    """Writes a stop flag that the training loop checks."""
    check_token(request)
    STOP_FLAG.write_text("stop")
    return JSONResponse({"status": "stop flag written"})


def main() -> None:
    global RUN_DIR, ENGINE_RUN, STOP_FLAG, TOKEN, HTML_PATH  # noqa: PLW0603
    parser = argparse.ArgumentParser(description="McRLTrainer dashboard")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--run-dir", default=str(RUN_DIR))
    parser.add_argument("--token", type=str, default="mcrl")
    args = parser.parse_args()

    RUN_DIR = pathlib.Path(args.run_dir)
    ENGINE_RUN = ROOT / "engine" / "run"
    STOP_FLAG = RUN_DIR / "stop_flag"
    TOKEN = args.token

    # Try to find the HTML file
    candidates = [
        TRAINER / "dashboard" / "index.html",
        pathlib.Path(__file__).resolve().parents[2] / "dashboard" / "index.html",
    ]
    for c in candidates:
        if c.is_file():
            HTML_PATH = c
            break

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
