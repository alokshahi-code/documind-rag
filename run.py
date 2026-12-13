#!/usr/bin/env python
"""Unified launcher for the backend and Streamlit frontend.

Examples:
    python run.py                 # start FastAPI on 127.0.0.1:8000
    python run.py --reload        # development mode with auto-reload
    python run.py --frontend      # start only Streamlit on :8501
    python run.py --all           # start backend + frontend together
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend" / "streamlit_app.py"


def _prepare_environment() -> None:
    """Make the backend importable, including in uvicorn reload subprocesses."""
    backend_str = str(BACKEND)
    if backend_str not in sys.path:
        sys.path.insert(0, backend_str)
    current = os.environ.get("PYTHONPATH", "")
    parts = [part for part in current.split(os.pathsep) if part]
    if backend_str not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([backend_str, *parts])


def run_backend(host: str, port: int, reload: bool, log_level: str) -> None:
    _prepare_environment()
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=reload,
        log_level=log_level.lower(),
    )


def run_frontend(port: int) -> None:
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(FRONTEND),
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1",
    ]
    subprocess.run(command, check=False, env=os.environ.copy(), cwd=str(ROOT))


def _stop(process: subprocess.Popen[bytes] | None, *, grace_seconds: float = 10.0) -> None:
    """Stop a child process, allowing it to exit on its own first."""
    if process is None or process.poll() is not None:
        return
    try:
        process.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def run_all(host: str, port: int, frontend_port: int, log_level: str) -> None:
    backend = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--host", host, "--port", str(port),
         "--log-level", log_level],
        env=os.environ.copy(),
        cwd=str(ROOT),
    )
    frontend = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(FRONTEND),
            "--server.port",
            str(frontend_port),
            "--server.address",
            "127.0.0.1",
        ],
        env=os.environ.copy(),
        cwd=str(ROOT),
    )
    try:
        while backend.poll() is None and frontend.poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        _stop(frontend)
        _stop(backend)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Intelligent Document Q&A launcher")
    parser.add_argument("--host", default="127.0.0.1", help="Backend bind address")
    parser.add_argument("--port", type=int, default=8000, help="Backend port")
    parser.add_argument("--frontend-port", type=int, default=8501, help="Streamlit port")
    parser.add_argument("--reload", action="store_true", help="Enable backend auto-reload")
    parser.add_argument("--frontend", action="store_true", help="Run only the Streamlit UI")
    parser.add_argument("--all", action="store_true", help="Run backend and frontend together")
    parser.add_argument("--log-level", default="info", help="Uvicorn log level")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        if args.frontend:
            run_frontend(args.frontend_port)
        elif args.all:
            run_all(args.host, args.port, args.frontend_port, args.log_level)
        else:
            run_backend(args.host, args.port, args.reload, args.log_level)
    except KeyboardInterrupt:
        print("\nShutting down...")


if __name__ == "__main__":
    main()
