"""The app's local server: pages from app/static, the queue and the results as JSON. Listens on this computer only."""
from __future__ import annotations

import json
import math
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from app import settings as S
from app.forecast import size, total_of
from app.jobs import Queue
from app.results import Results

NAME = "sunken-sims"
FILES = {"/": "index.html", "/app.js": "app.js", "/app.css": "app.css", "/icon.png": "icon.png", "/cinzel.woff2": "cinzel.woff2", "/favicon.ico": "icon.ico",
         "/api/data": "data.json"}
# not mimetypes: on Windows it reads the registry, where .js is often text/plain, and the browser then refuses the script
KINDS = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".json": "application/json; charset=utf-8", ".png": "image/png", ".woff2": "font/woff2", ".ico": "image/x-icon"}


def preview(raw: dict) -> dict:
    """What the run will go through: its items and the number of item sets."""
    return size(S.check(raw))


def gains(query: dict) -> dict:
    """What every item adds alone on the bare hero, percent, per spec, at the level and against the number of targets."""
    from farm.top import table

    def number(name: str, usual: str, title: str) -> int:
        raw = query.get(name, [usual])[0]
        return S.whole(int(raw) if raw.isdecimal() else None, name, title)

    level, targets = number("level", "15", "Hero level"), number("targets", "5", "Targets")
    out = {}
    for h in S.data()["heroes"]:
        t = table(h["id"], level, targets)
        at = [t["specs"].index(s["id"]) for s in h["specs"]]  # the app shows the specs in the map's order
        out[h["id"]] = {r["code"]: [round((r["dps"][i] / t["bare"][i] - 1) * 100, 1) for i in at] for r in t["items"]}
    return out


def forecast(queue: Queue, raw) -> dict:
    """Time and fights of every run of the form."""
    jobs = S.check_all(raw) if isinstance(raw, list) else []
    plans = [queue.forecast.predict(s, total_of(s)) for s in jobs]
    known = [p for p in plans if p]
    out = {"runs": [p and {k: p[k] for k in ("seconds", "low", "high", "source", "fights")} for p in plans], "missing": len(plans) - len(known)}
    if known:
        # independent errors partly cancel in a sum: the spread is added in squares
        seconds = sum(p["seconds"] for p in known)
        out.update(seconds=seconds, fights=sum(p["fights"] for p in known),
                   low=max(0.0, seconds - math.sqrt(sum((p["seconds"] - p["low"]) ** 2 for p in known))),
                   high=seconds + math.sqrt(sum((p["high"] - p["seconds"]) ** 2 for p in known)),
                   sources={k: sum(p["source"] == k for p in known) for k in ("run", "measure", "near", "rough")})
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = NAME
    protocol_version = "HTTP/1.1"
    queue: Queue
    results: Results
    quit = staticmethod(lambda: None)
    seen = 0.0

    def log_message(self, *_args) -> None:
        pass

    # ---- replies
    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value, code: int = 200) -> None:
        self._send(code, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _allowed(self, change: bool) -> bool:
        """Another web page must not read or start anything: its requests carry another host, or lack the app's header."""
        port = self.server.server_address[1]
        if self.headers.get("Host", "") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self._json({"error": "foreign address"}, 403)
            return False
        if change and self.headers.get("X-Sunken-Sims") != "1":
            self._json({"error": "the request is not from the app"}, 403)
            return False
        return True

    def _answer(self, work) -> None:
        try:
            self._json(work())
        except S.Bad as exc:
            self._json({"error": str(exc)}, 400)
        except KeyError as exc:
            self._json({"error": f"no such run: {exc.args[0] if exc.args else ''}"}, 404)
        except (BrokenPipeError, ConnectionError):
            pass
        except Exception as exc:
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    # ---- requests
    def do_GET(self) -> None:
        if not self._allowed(False):
            return
        url = urlparse(self.path)
        type(self).seen = time.time()
        if url.path in FILES:
            path = S.STATIC / FILES[url.path]
            if not path.exists():
                self._send(404, b"", "text/plain")
                return
            self._send(200, path.read_bytes(), KINDS[path.suffix])
        elif url.path == "/api/hello":
            self._json({"app": NAME})
        elif url.path == "/api/queue":
            self._answer(self.queue.views)
        elif url.path == "/api/speed":
            self._answer(self.queue.speed)
        elif url.path == "/api/limits":
            self._answer(self.queue.limits)
        elif url.path == "/api/gains":
            self._answer(lambda: gains(parse_qs(url.query)))
        elif url.path == "/api/runs":
            self._answer(self.results.summaries)
        elif m := re.fullmatch(r"/api/runs/([^/]+)", url.path):
            self._answer(lambda: self.results.full(m[1]))
        elif m := re.fullmatch(r"/api/queue/([^/]+)/log", url.path):
            self._answer(lambda: {"log": self.queue.log(m[1])})
        else:
            self._json({"error": "no such page", "query": parse_qs(url.query)}, 404)

    def do_POST(self) -> None:
        if not self._allowed(True):
            self.close_connection = True  # the body was not read
            return
        try:
            size = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(size) or b"null") if size <= 1 << 20 else None
        except ValueError:
            self._json({"error": "not JSON"}, 400)
            return
        path = urlparse(self.path).path
        done = {"ok": True}
        if path == "/api/queue":
            self._answer(lambda: {"ids": self.queue.add(body if isinstance(body, list) else [])})
        elif path == "/api/preview":
            self._answer(lambda: preview(body))
        elif path == "/api/forecast":
            self._answer(lambda: forecast(self.queue, body))
        elif path == "/api/limits":
            self._answer(lambda: self.queue.set_limits(body))
        elif path == "/api/measure":
            self._answer(lambda: {"waiting": self.queue.measure(body if isinstance(body, list) else [])})
        elif path == "/api/measure/stop":
            self._answer(lambda: self.queue.measure_stop() or done)
        elif path == "/api/quit":
            self._json(done)
            threading.Thread(target=self.quit, daemon=True).start()
        elif m := re.fullmatch(r"/api/queue/([^/]+)/(pause|resume|first|remove|cancel)", path):
            self._answer(lambda: getattr(self.queue, m[2])(m[1]) or done)
        elif m := re.fullmatch(r"/api/queue/([^/]+)/(up|down)", path):
            self._answer(lambda: self.queue.move(m[1], -1 if m[2] == "up" else 1) or done)
        elif m := re.fullmatch(r"/api/queue/([^/]+)/off", path):
            self._answer(lambda: self.queue.off(m[1], body) or done)
        elif m := re.fullmatch(r"/api/runs/([^/]+)/remove", path):
            self._answer(lambda: self.results.remove(m[1]) or done)
        else:
            self._json({"error": "no such command"}, 404)


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address) -> None:
        if not isinstance(sys.exc_info()[1], ConnectionError):  # a closed page is no error
            super().handle_error(request, client_address)


def serve(queue: Queue, port: int, results: Results | None = None) -> ThreadingHTTPServer:
    handler = type("AppHandler", (Handler,), {"queue": queue, "results": results or Results(queue)})
    server = Server(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server
