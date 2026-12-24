"""Start the app: the local server and its window.

    python -m app                 the window (Edge or Chrome without tabs; else a tab of the default browser)
    python -m app --no-window     the server only

A second start opens a window of the server that already runs. When the window is closed and the queue is empty, the app
ends; with runs in the queue it stays in the background until they are done.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
RUNS = REPO.parent / "sunken-sim-runs" / "app"
PORT = 47615


def alive(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/hello", timeout=2) as r:
            return json.load(r).get("app") == "sunken-sims"
    except (OSError, ValueError):
        return False


def browser() -> str | None:
    """Edge (part of Windows), else Chrome."""
    roots = [os.environ.get(k) for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    for tail in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"):
        for root in filter(None, roots):
            if (Path(root) / tail).exists():
                return str(Path(root) / tail)
    return None


def window(url: str, home: Path) -> subprocess.Popen | None:
    """The app's own window. Its profile is separate, so the process lives exactly as long as the window."""
    exe = browser()
    if exe is None:
        webbrowser.open(url)
        return None
    home.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([exe, f"--app={url}", f"--user-data-dir={home}", "--no-first-run", "--no-default-browser-check",
                             "--window-size=1360,900"])


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m app")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--runs", default=str(RUNS), help="folder of the app's runs")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    home = Path(args.runs) / "window"
    if alive(args.port):
        if not args.no_window:
            window(url, home)
        return 0

    Path(args.runs).mkdir(parents=True, exist_ok=True)
    os.environ["FARM_DATA"] = str(Path(args.runs) / "cache")  # the form's own item spaces; each run has its folder
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:  # pythonw has no console
            setattr(sys, name, open(Path(args.runs) / "app.log", "a", encoding="utf-8", buffering=1))
    from app.jobs import Queue
    from app.server import serve

    queue = Queue(Path(args.runs))
    server = serve(queue, args.port)
    handler = server.RequestHandlerClass
    over = threading.Event()
    handler.quit = staticmethod(over.set)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    queue.start()
    if args.no_window:
        print(url, flush=True)
    else:
        window(url, home)
    try:
        # An open page asks for the queue every few seconds; two minutes of silence mean that every window is closed.
        # (A sleeping PC looks the same, so the silence is counted in loop steps, not by the clock.)
        silent, last = 0, -1.0
        while not over.wait(5):
            silent = 0 if handler.seen != last else silent + 5
            last = handler.seen
            if not args.no_window and silent >= 120 and not queue.busy:
                break
    except KeyboardInterrupt:
        pass
    queue.close()
    server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
