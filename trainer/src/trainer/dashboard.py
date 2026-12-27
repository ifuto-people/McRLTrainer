"""McRLTrainer dashboard — mockup-based UI with 3D preview, diagnostics, real data."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import socket
import subprocess
import sys
import time
import shutil
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from starlette.requests import Request

app = FastAPI(title="McRLTrainer", docs_url=None, redoc_url=None)

ROOT = pathlib.Path(__file__).resolve().parents[3]
TRAINER = ROOT / "trainer"
RUN_DIR = ROOT / "runs" / "sword_v1"
ENGINE_RUN = ROOT / "engine" / "run"
STOP_FLAG = RUN_DIR / "stop_flag"
TOKEN = ""
HTML_PATH = TRAINER / "dashboard" / "index.html"
SESSION_PROC: subprocess.Popen | None = None
SESSION_LOG = None


def check_token(request: Request) -> None:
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
    return FileResponse(HTML_PATH, media_type="text/html")


@app.get("/api/runtime")
def runtime(request: Request) -> JSONResponse:
    probes = tail_jsonl(RUN_DIR / "sys_metrics.jsonl", 1)
    bench = tail_jsonl(RUN_DIR / "bench_metrics.jsonl", 1)
    # Battle count from engine
    battle_count = 0
    for bc in [ENGINE_RUN / "battle_count.txt", ENGINE_RUN / "run" / "battle_count.txt"]:
        if bc.is_file():
            try:
                battle_count = int(bc.read_text().strip())
            except ValueError:
                pass
    return JSONResponse({
        "probe": probes[-1] if probes else None,
        "benchmark": bench[-1] if bench else None,
        "battle_count": battle_count,
    })


@app.get("/api/milestones")
def milestones(request: Request) -> JSONResponse:
    for p in [ENGINE_RUN / "run" / "milestones.jsonl", RUN_DIR / "milestones.jsonl"]:
        if p.is_file():
            return JSONResponse(tail_jsonl(p, 100))
    return JSONResponse([])


@app.get("/api/metrics")
def metrics(request: Request) -> JSONResponse:
    return JSONResponse(tail_jsonl(RUN_DIR / "train_metrics.jsonl", 100))


@app.get("/api/replays")
def replays(request: Request) -> JSONResponse:
    replay_files = []
    for d in [ENGINE_RUN / "replays", RUN_DIR / "replays"]:
        if d.is_dir():
            for f in sorted(d.glob("*.mcpr"), key=lambda x: x.stat().st_mtime, reverse=True):
                replay_files.append({"name": f.name, "size": f.stat().st_size})
    return JSONResponse(replay_files[:20])


@app.get("/api/replay/{name}")
def download_replay(name: str, request: Request) -> FileResponse:
    for d in [ENGINE_RUN / "replays", RUN_DIR / "replays"]:
        f = d / name
        if f.is_file() and f.suffix == ".mcpr":
            return FileResponse(f, filename=name, media_type="application/gzip")
    raise HTTPException(404, "Replay not found")


@app.post("/api/save_replay")
def save_replay(request: Request) -> JSONResponse:
    src_dir = ENGINE_RUN / "replays"
    dst_dir = RUN_DIR / "replays"
    dst_dir.mkdir(parents=True, exist_ok=True)
    if src_dir.is_dir():
        for f in src_dir.glob("*.mcpr"):
            shutil.copy2(f, dst_dir / f.name)
    return JSONResponse({"saved": len(list(dst_dir.glob("*.mcpr")))})


def _session_path() -> pathlib.Path:
    return RUN_DIR / "session.json"


def _pid_running(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, check=False,
        )
        return str(pid) in result.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _rcon_ready() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 25575), timeout=1.5):
            return True
    except OSError:
        return False


def _read_session() -> dict[str, Any]:
    path = _session_path()
    if not path.is_file():
        return {"running": False}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"running": False}
    pid = data.get("pid")
    alive = SESSION_PROC.poll() is None if SESSION_PROC is not None else _pid_running(pid)
    data["running"] = bool(alive)
    data["server"] = _rcon_ready()
    return data


def _write_session(data: dict[str, Any]) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    _session_path().write_text(json.dumps(data, indent=2), encoding="utf-8")


def _ensure_engine() -> None:
    if _rcon_ready():
        return
    java_home = r"C:\Program Files\Eclipse Adoptium\jdk-21.0.12.101-hotspot"
    env = {**os.environ, "JAVA_HOME": java_home, "Path": java_home + r"\bin;" + os.environ.get("Path", "")}
    log = (ENGINE_RUN / "dashboard-server.log").open("ab")
    subprocess.Popen(
        [str(ROOT / "engine" / "gradlew.bat"), "runServer", "--no-daemon"],
        cwd=str(ROOT / "engine"),
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    for _ in range(40):
        if _rcon_ready():
            return
        time.sleep(2)
    raise HTTPException(503, "Minecraft server did not become ready")


@app.get("/api/session")
def session_status(request: Request) -> JSONResponse:
    return JSONResponse(_read_session())


@app.post("/api/session/start")
def start_session(request: Request) -> JSONResponse:
    global SESSION_PROC, SESSION_LOG
    current = _read_session()
    if current.get("running"):
        return JSONResponse({"status": "already_running", **current})
    if STOP_FLAG.exists():
        STOP_FLAG.unlink()
    _ensure_engine()
    python = TRAINER / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        python = pathlib.Path(sys.executable)
    log_path = RUN_DIR / "session.log"
    SESSION_LOG = log_path.open("wb")
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": str(TRAINER / "src"),
    }
    cmd = [
        str(python), "-u", str(ROOT / "scripts" / "run_sword_training.py"),
        "--attach", "--resume", "--updates", "1000", "--ticks", "2400", "--arenas", "4",
    ]
    SESSION_PROC = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=SESSION_LOG,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    payload = {
        "status": "started",
        "pid": SESSION_PROC.pid,
        "started_at": time.time(),
        "running": True,
        "server": True,
    }
    _write_session(payload)
    return JSONResponse(payload)


@app.post("/api/stop")
@app.post("/api/session/stop")
def stop_training(request: Request) -> JSONResponse:
    STOP_FLAG.write_text("stop")
    return JSONResponse({"status": "stop flag written", **_read_session()})


# ── Preview + Diagnostics ──
from trainer.preview import register_preview_endpoints

def _get_run_dir():
    return RUN_DIR

def _get_engine_run():
    return ENGINE_RUN

register_preview_endpoints(app, _get_run_dir, _get_engine_run)


# ── Screen recording (FFmpeg) ──
_recording_proc = None

@app.post("/api/record/start")
def start_recording(request: Request, duration: int = 60) -> JSONResponse:
    global _recording_proc
    from trainer.recorder import record_screen, find_ffmpeg
    if not find_ffmpeg():
        return JSONResponse({"error": "FFmpeg not found"})
    out = RUN_DIR / "previews" / f"match_{int(time.time())}.mp4"
    _recording_proc = record_screen(str(out), duration)
    if _recording_proc:
        return JSONResponse({"status": "recording", "output": str(out), "duration": duration})
    return JSONResponse({"error": "Failed to start"})


@app.post("/api/record/stop")
def stop_recording(request: Request) -> JSONResponse:
    global _recording_proc
    if _recording_proc:
        _recording_proc.terminate()
        _recording_proc = None
        return JSONResponse({"status": "stopped"})
    return JSONResponse({"error": "not recording"})


@app.get("/api/record/list")
def list_recordings(request: Request) -> JSONResponse:
    previews = RUN_DIR / "previews"
    if not previews.is_dir():
        return JSONResponse([])
    return JSONResponse([{"name": f.name, "size_mb": round(f.stat().st_size / 1048576, 1)}
                         for f in sorted(previews.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True)])


@app.get("/api/record/download/{name}")
def download_recording(name: str, request: Request) -> FileResponse:
    f = RUN_DIR / "previews" / name
    if f.is_file():
        return FileResponse(f, media_type="video/mp4", filename=name)
    raise HTTPException(404)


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
