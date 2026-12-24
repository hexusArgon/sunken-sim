"""The queue: runs go one after another, each in its own process and its own folder.

<runs>/app/<id>/settings.json  the form's settings
                state.json     status, time spent, the last error
                log.txt        output of tools/run_opencl.py and of the report
                runtime.json, checkpoints/, results/   written by tools/run_opencl.py
                enriched.json  the report the pages show (tools/*_html_enrich.py)

Statuses: queued -> running -> report -> done; paused (a stop with its checkpoint kept), failed.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from app import settings as S
from farm.paths import atomic_write

REPO = Path(__file__).resolve().parents[1]
ACTIVE = ("running", "report")


def python() -> str:
    """python.exe next to pythonw.exe: the workers need real output streams."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.with_name("python.exe")).exists():
        return str(exe.with_name("python.exe"))
    return str(exe)


def read(path: Path, default=None):
    for _ in range(5):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
        except (OSError, ValueError):  # caught in the middle of a replace on Windows
            time.sleep(0.05)
    return default


class Queue:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.closing = False
        self.proc: subprocess.Popen | None = None
        self.current: str | None = None
        for job in self.ids():
            state = self.state(job)
            if state["status"] in ACTIVE:  # the app was closed or the PC switched off in the middle
                if state["status"] == "report":
                    self.put(job, status="queued", note="")
                else:
                    self.put(job, status="paused", note="Прогон прервался вместе с приложением. Продолжится с сохранённого места.")
        self.thread = threading.Thread(target=self._work, name="queue", daemon=True)

    def start(self) -> None:
        self.thread.start()

    # ---- files
    def folder(self, job: str) -> Path:
        if not re.fullmatch(r"[0-9a-z_\-]{1,120}", job):
            raise KeyError(job)
        path = self.root / job
        if not (path / "settings.json").exists():
            raise KeyError(job)
        return path

    def ids(self) -> list[str]:
        return sorted(p.parent.name for p in self.root.glob("*/settings.json"))

    def settings(self, job: str) -> dict:
        return {**S.DEFAULTS, **read(self.folder(job) / "settings.json", {})}

    def state(self, job: str) -> dict:
        return {"status": "queued", "note": "", "seconds": 0.0, "created": 0.0, "order": 0.0,
                **read(self.folder(job) / "state.json", {})}

    def put(self, job: str, **change) -> dict:
        with self.lock:
            state = {**self.state(job), **change}
            atomic_write(self.folder(job) / "state.json", json.dumps(state, ensure_ascii=False, indent=1))
            return state

    # ---- what the pages see
    def view(self, job: str) -> dict:
        s, state = self.settings(job), self.state(job)
        out = {"id": job, "settings": s, **state}
        run = read(self.root / job / "runtime.json", {}) or {}
        if state["status"] in ("running", "paused", "failed"):
            text = run.get("status_text", "")
            out["total"] = run.get("N")
            out["done"] = run.get("done", 0)
            out["polishing"] = text.startswith("доводка")
            out["line"] = text.splitlines()[0] if out["polishing"] else ""
            best = re.search(r"лучший DPS ([0-9][0-9 \u00a0.,]*)", text)
            out["best"] = best.group(1).strip() if best and not out["polishing"] else ""
            left = re.search(r"осталось ([0-9:]*:[0-9]{2})\s*$", text, re.M)
            out["left"] = left.group(1) if left and not out["polishing"] else ""
        if state["status"] == "running" and state.get("began"):
            out["seconds"] = state["seconds"] + time.time() - state["began"]
        return out

    def views(self) -> list[dict]:
        rows = []
        for job in self.ids():
            try:
                rows.append(self.view(job))
            except KeyError:
                continue
        return sorted(rows, key=lambda r: (r["order"], r["id"]))

    def log(self, job: str, tail: int = 20000) -> str:
        path = self.folder(job) / "log.txt"
        if not path.exists():
            return ""
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - tail))
            return f.read().decode("utf-8", "replace")

    # ---- buttons
    def add(self, raw: list[dict]) -> list[str]:
        if not raw:
            raise S.Bad("выбери хотя бы одну специализацию")
        ready = [S.check(one) for one in raw]  # all or none
        out = []
        with self.lock:
            for s in ready:
                now = time.time()
                base = time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + f"-{s['hero']}-{s['spec']}"
                job, n = base, 2
                while (self.root / job).exists():
                    job, n = f"{base}-{n}", n + 1
                (self.root / job).mkdir(parents=True)
                atomic_write(self.root / job / "settings.json", json.dumps(s, ensure_ascii=False, indent=1))
                self.put(job, status="queued", created=now, order=now)
                out.append(job)
        self.wake.set()
        return out

    def pause(self, job: str) -> None:
        with self.lock:
            status = self.state(job)["status"]
            if status == "queued":
                self.put(job, status="paused", note="")
            elif status == "running" and job == self.current:
                (self.folder(job) / "request-stop").write_text("", encoding="utf-8")
                self.put(job, note="Останавливается, сохраняет место…")

    def resume(self, job: str) -> None:
        with self.lock:
            if self.state(job)["status"] in ("paused", "failed"):
                self.put(job, status="queued", note="", order=time.time())
        self.wake.set()

    def first(self, job: str) -> None:
        with self.lock:
            waiting = [self.state(j)["order"] for j in self.ids() if self.state(j)["status"] == "queued"]
            if self.state(job)["status"] == "queued":
                self.put(job, order=min(waiting) - 1)

    def remove(self, job: str) -> None:
        with self.lock:
            if job == self.current or self.state(job)["status"] in ACTIVE:
                raise S.Bad("прогон идёт: сначала поставь его на паузу")
            shutil.rmtree(self.folder(job))

    @property
    def busy(self) -> bool:
        return self.current is not None or any(self.state(j)["status"] == "queued" for j in self.ids())

    def close(self) -> None:
        """Pause the run and wait for its checkpoint."""
        self.closing = True
        self.wake.set()
        if self.current:
            self.pause(self.current)
        if self.thread.is_alive():
            self.thread.join(120)

    # ---- the worker
    def _work(self) -> None:
        while not self.closing:
            job = None
            with self.lock:
                waiting = [j for j in self.ids() if self.state(j)["status"] == "queued"]
                if waiting:
                    job = min(waiting, key=lambda j: (self.state(j)["order"], j))
                    self.current = job
            if job is None:
                self.wake.wait(2)
                self.wake.clear()
                continue
            try:
                self._run(job)
            except Exception as exc:  # one broken run never stops the queue
                try:
                    self.put(job, status="failed", note=f"{type(exc).__name__}: {exc}")
                except Exception:
                    pass
            finally:
                self.current = self.proc = None

    def command(self, job: str) -> list[str]:
        s, folder = self.settings(job), self.folder(job)
        cmd = [python(), "-B", str(REPO / "tools" / "run_opencl.py"), "--hero", s["hero"], "--spec", s["spec"],
               "--top", str(s["top"]), "--targets", str(s["targets"]), "--pool", s["pool"], "--workers", str(s["workers"]),
               "--data", str(folder), "--watch-stdin"]
        for key in ("add", "force", "ban"):
            if s[key]:
                cmd += [f"--{key}", "+".join(s[key])]
        if S.scenario(s):
            cmd += ["--scenario", S.scenario(s)]
        if s["budget"]:
            cmd += ["--budget", str(s["budget"] * 60)]
        if not s["polish"]:
            cmd += ["--no-polish"]
        return cmd

    def _process(self, job: str, cmd: list[str], env: dict) -> int:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", **env}
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with (self.folder(job) / "log.txt").open("ab") as log:
            log.write(f"\n== {time.strftime('%d.%m.%Y %H:%M:%S')} {' '.join(cmd[2:])}\n".encode())
            log.flush()
            # the pipe is never written: when the app dies it closes, and the run pauses itself with its checkpoint
            self.proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdin=subprocess.PIPE, stdout=log,
                                         stderr=subprocess.STDOUT, creationflags=flags)
            try:
                return self.proc.wait()
            finally:
                self.proc.stdin.close()

    def _run(self, job: str) -> None:
        folder = self.folder(job)
        if not self._finished(job):
            (folder / "request-stop").unlink(missing_ok=True)
            began = time.time()
            self.put(job, status="running", note="", began=began)
            code = self._process(job, self.command(job), {})
            spent = self.state(job)["seconds"] + time.time() - began
            self.put(job, seconds=spent, began=None)
            run = read(folder / "runtime.json", {}) or {}
            if code == 2 and run.get("status") == "preflight-failed":
                self.put(job, status="failed", note="Видеокарта не прошла проверку точности, прогон не начат. Подробности в журнале.")
                return
            if code or run.get("status") not in ("complete", "stopped"):
                self.put(job, status="failed", note=self._error(job) or f"Прогон остановился с ошибкой (код {code}).")
                return
            if run["status"] == "stopped":
                errors = (run.get("result") or {}).get("errors")
                self.put(job, status="failed" if errors else "paused",
                         note=f"Ошибок в прогоне: {errors}. Подробности в журнале." if errors else "Место сохранено.")
                return
            polish = (run.get("result") or {}).get("polish") or {}
            self.put(job, polish=polish, note=f"Доводка не удалась, показан результат перебора: {polish['error']}" if polish.get("error") else "")
        self.report(job)

    def _finished(self, job: str) -> bool:
        run = read(self.root / job / "runtime.json", {}) or {}
        return run.get("status") == "complete" and self.result(job) is not None

    def result(self, job: str) -> Path | None:
        path = ((read(self.root / job / "runtime.json", {}) or {}).get("result") or {}).get("path")
        if path and Path(path).exists():
            return Path(path)
        found = sorted((self.root / job / "results").glob("*.json"), key=lambda p: p.stat().st_mtime)
        return found[-1] if found else None

    def report(self, job: str) -> None:
        """Sources, buttons, stats and alternatives of the shown builds."""
        s, folder = self.settings(job), self.folder(job)
        self.put(job, status="report")
        tool = s["hero"] if s["hero"] in ("mage", "priest") else "class"
        result, upper = self.result(job), s["hero"].upper()
        env = {"HERO": s["hero"], "SPEC": s["spec"], "TOP": str(s["top"]), "FARM": str(result), "OUT": str(folder / "enriched.json"),
               "TARGETS": str(s["targets"]), "POOL": s["pool"], "PRESET": S.preset(s), "FARM_DATA": str(folder),
               "FARM_SCENARIO": S.scenario(s), f"{upper}_SPEC": s["spec"], f"{upper}_TOP": str(s["top"]), f"{upper}_FARM": str(result)}
        code = self._process(job, [python(), "-B", str(REPO / "tools" / f"{tool}_html_enrich.py"), str(s["shown"])], env)
        if code or not (folder / "enriched.json").exists():
            self.put(job, status="failed", note="Прогон посчитан, отчёт не собрался: " + (self._error(job) or f"код {code}"))
            return
        self.put(job, status="done", finished=time.time())

    def _error(self, job: str) -> str:
        """The last exception line of the log."""
        rows = [r.strip() for r in self.log(job, 8000).splitlines()]
        found = [r for r in rows if re.match(r"^(?:[A-Za-z_.]*(?:Error|Exception|Exit)\b|GPU parity)", r)]
        return found[-1][:400] if found else ""
