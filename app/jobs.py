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
from app.forecast import Forecast, size, total_of
from farm import limits
from farm.catalog import own_parts
from farm.paths import atomic_write

REPO = Path(__file__).resolve().parents[1]
ACTIVE = ("running", "report")
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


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
        self.forecast = Forecast(self.root)
        self.forecast.load = self.limits()
        self.limits_at: dict | None = None  # the limits since the start of what runs now, None: they were changed on the way
        self.to_measure: list[dict] = []  # settings whose speed is asked for; done while no run waits
        self.measuring: dict | None = None
        self.measure_note = ""
        self.pace: dict[str, tuple[float, int]] = {}  # first progress seen by this process: (time, sextuples)
        self.polish_from: dict[str, float] = {}
        for job in self.ids():
            state = self.state(job)
            if state["status"] in ACTIVE:  # the app was closed or the PC switched off in the middle
                if state["status"] == "report":
                    self.put(job, status="queued", note="")
                else:
                    self.put(job, status="paused", note="The run stopped together with the app. It will go on from the saved place.")
        self.thread = threading.Thread(target=self._work, name="queue", daemon=True)

    def start(self) -> None:
        self.thread.start()

    # ---- the limits of the load
    def limits(self) -> dict:
        return limits.clean(read(self.root / "limits.json", {}))

    def set_limits(self, raw) -> dict:
        """Counts at once, also for the run that goes: its processes read the file twice a second."""
        with self.lock:
            old, new = self.limits(), limits.clean({**self.limits(), **(raw if isinstance(raw, dict) else {})})
            if new != old:
                atomic_write(self.root / "limits.json", json.dumps(new))
                self.forecast.load = new
                self.limits_at = None
                self.pace.clear()  # the pace so far says nothing about the new one
            return new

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
            out["polishing"] = text.startswith("polishing")
            out["line"] = text.splitlines()[0] if out["polishing"] else ""
            best = re.search(r"best DPS ([0-9][0-9 \u00a0.,]*)", text)
            out["best"] = best.group(1).strip() if best and not out["polishing"] else ""
            scan = run.get("scan") or {}
            if scan:  # what the run still has in front of it: items finish one by one, talents and glyphs work to the end
                gone = set(s["gone"])
                items = [c for c in scan["items"] if c not in gone]
                k = min(scan["finished"], len(items))
                small = S.chosen(s)
                out["scan"] = {"left": [] if out["polishing"] else items[k:], "finished": items if out["polishing"] else items[:k],
                               "share": scan["share"], "forced": scan["forced"], "talents": small[0], "glyphs": small[1], "repair": scan.get("repair", 0)}
            left = re.search(r"left ([0-9:]*:[0-9]{2})\s*$", text, re.M)
            out["left"] = left.group(1) if left and not out["polishing"] else ""
        now = time.time()
        if state["status"] == "running" and state.get("began"):
            out["seconds"] = state["seconds"] + now - state["began"]
        if state["status"] in ("queued", "running", "paused", "report"):
            out["eta"] = self.eta(job, s, state, run, out, now)
        return out

    def eta(self, job: str, s: dict, state: dict, run: dict, out: dict, now: float) -> dict | None:
        """Seconds left. While the scan goes, the forecast corrected by the run's own pace."""
        total = run.get("N") or state.get("total")
        plan = self.forecast.predict(s, total) if total else None
        done = run.get("done", 0) if run.get("N") else 0
        if state["status"] == "report":
            return {"left": plan["parts"]["report"] if plan else None, "source": plan["source"] if plan else "pace"}
        first = self.pace.get(job)
        if plan is None:  # nothing is known about this computer yet: the bare pace
            if state["status"] == "running" and not out.get("polishing") and first and first[1] < done < total and now - first[0] >= 20:
                return {"left": (total - done) * (now - first[0]) / (done - first[1]), "source": "pace", "scan_only": True}
            return None
        if state["status"] == "running" and out.get("polishing"):
            gone = now - self.polish_from.get(job, now)
            return {"left": max(plan["parts"]["polish"] - gone, 0.0) + plan["parts"]["report"], "source": plan["source"]}
        if done and total:
            running = state["status"] == "running"
            return {"left": self.forecast.left(s, plan, first if running else None, now, done), "source": "pace" if running and first and now - first[0] >= 60 else plan["source"]}
        gone = now - state["began"] if state.get("began") and state["status"] == "running" else 0.0
        return {"left": max(plan["seconds"] - gone, plan["parts"]["report"]), "source": plan["source"]}

    def sample(self, job: str) -> None:
        run = read(self.root / job / "runtime.json", {}) or {}
        if run.get("status_text", "").startswith("polishing"):
            self.polish_from.setdefault(job, time.time())
        elif run.get("done") and run.get("started_unix", 0) >= (self.state(job).get("began") or 0) - 1:
            self.pace.setdefault(job, (run.get("updated_unix") or time.time(), run["done"]))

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
            raise S.Bad("choose at least one specialization")
        ready = S.check_all(raw)  # all or none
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
                try:
                    total = total_of(s)
                except Exception:  # the run itself will tell what is wrong
                    total = None
                self.put(job, status="queued", created=now, order=now, total=total)
                out.append(job)
        self.interrupt_measure()
        self.wake.set()
        return out

    def measure(self, raw: list[dict]) -> int:
        """Ask for the speed of these specs on this computer."""
        ready = S.check_all(raw)
        with self.lock:
            self.measure_note = ""
            waiting = {self.forecast.key(s) for s in self.to_measure}
            if self.measuring:
                waiting.add(self.forecast.key(self.measuring))
            for s in ready:
                got = self.forecast.units(s)
                if self.forecast.key(s) not in waiting and not (got and got[1] in ("run", "measure")):
                    waiting.add(self.forecast.key(s))
                    self.to_measure.append(s)
        self.wake.set()
        return len(self.to_measure)

    def measure_stop(self) -> None:
        with self.lock:
            self.to_measure.clear()
        self.interrupt_measure()

    def interrupt_measure(self) -> None:
        with self.lock:
            if self.measuring and self.proc and self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()  # the sample ends by itself when its input closes

    def speed(self) -> dict:
        with self.lock:
            return {"device": self.forecast.data["device"], "known": self.forecast.measured(), "waiting": len(self.to_measure),
                    "measuring": f"{self.measuring['hero']}/{self.measuring['spec']}" if self.measuring else None,
                    "note": self.measure_note, "runs": len(self.forecast.data["runs"]), "limits": self.forecast.load}

    def pause(self, job: str) -> None:
        with self.lock:
            status = self.state(job)["status"]
            if status == "queued":
                self.put(job, status="paused", note="")
            elif status == "running" and job == self.current:
                self.put(job, relaunch=False)
                (self.folder(job) / "request-stop").write_text("", encoding="utf-8")
                self.put(job, note="Stopping, saving the place…")

    def resume(self, job: str) -> None:
        with self.lock:
            if self.state(job)["status"] in ("paused", "failed"):
                self.put(job, status="queued", note="", order=time.time())
                self.interrupt_measure()
        self.wake.set()

    def first(self, job: str) -> None:
        with self.lock:
            waiting = [self.state(j)["order"] for j in self.ids() if self.state(j)["status"] == "queued"]
            if self.state(job)["status"] == "queued":
                self.put(job, order=min(waiting) - 1)

    def move(self, job: str, step: int) -> None:
        """One place up (-1) or down (+1) among the waiting runs."""
        with self.lock:
            rows = sorted((j for j in self.ids() if self.state(j)["status"] == "queued"), key=lambda j: (self.state(j)["order"], j))
            if job not in rows:
                return
            i = rows.index(job)
            k = i + step
            if 0 <= k < len(rows):
                rows[i], rows[k] = rows[k], rows[i]
                base = time.time()
                for n, j in enumerate(rows):
                    self.put(j, order=base + n * 1e-3)

    def off(self, job: str, codes) -> None:
        """Switch items, talents or glyphs off for the rest of the run. A running one stops, its checkpoint is rewritten without
        them (farm/switch_off.py) and it goes on by itself."""
        with self.lock:
            s, state = self.settings(job), self.state(job)
            if state["status"] in ("report", "done"):
                raise S.Bad("the run is finished")
            if not isinstance(codes, list) or not codes or not all(isinstance(c, str) for c in codes):
                raise S.Bad("choose what to switch off")
            new = S.check({**s, "gone": [*s["gone"], *[c for c in codes if c not in s["gone"]]]})
            if new["gone"] == s["gone"]:
                raise S.Bad("this is not in the run")
            size(new)  # the rest must still make a run
            atomic_write(self.folder(job) / "settings.json", json.dumps(new, ensure_ascii=False, indent=1))
            if state["status"] == "running" and job == self.current:
                (self.folder(job) / "request-stop").write_text("", encoding="utf-8")
                self.put(job, relaunch=True, note="Switching off, the run goes on by itself in about a minute…")

    def cancel(self, job: str) -> None:
        """Stop the run and delete it with everything it has counted."""
        with self.lock:
            state = self.state(job)
            if job != self.current:
                shutil.rmtree(self.folder(job))
                return
            self.put(job, cancel=True, note="Cancelling…")
            (self.folder(job) / "request-stop").write_text("", encoding="utf-8")
            if state["status"] == "report" and self.proc:
                self.proc.terminate()

    def remove(self, job: str) -> None:
        with self.lock:
            if job == self.current or self.state(job)["status"] in ACTIVE:
                raise S.Bad("the run is going: pause it first")
            shutil.rmtree(self.folder(job))

    @property
    def busy(self) -> bool:
        return self.current is not None or any(self.state(j)["status"] == "queued" for j in self.ids())

    def close(self) -> None:
        """Pause the run and wait for its checkpoint."""
        self.closing = True
        self.wake.set()
        self.measure_stop()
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
                elif self.to_measure:
                    self.measuring = self.to_measure.pop(0)
            if job is None and self.measuring:
                try:
                    self._measure(self.measuring)
                except Exception as exc:
                    self.measure_note = f"{type(exc).__name__}: {exc}"
                finally:
                    self.measuring = self.proc = None
                continue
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
                with self.lock:
                    self.current = self.proc = None
                    try:
                        if self.state(job).get("cancel"):
                            shutil.rmtree(self.folder(job), ignore_errors=True)
                    except KeyError:
                        pass

    def command(self, job: str) -> list[str]:
        s, folder = self.settings(job), self.folder(job)
        cmd = [python(), "-B", str(REPO / "tools" / "run_opencl.py"), "--hero", s["hero"], "--spec", s["spec"],
               "--top", str(s["top"]), "--targets", str(s["targets"]), "--pool", s["pool"], "--workers", str(s["workers"]),
               "--data", str(folder), "--watch-stdin", "--level", str(s["level"]), "--esc-points", str(S.esc_points(s))]
        for key, codes in own_parts(S.preset(s)).items():
            cmd += [f"--{key}", "+".join(codes)]
        if s["esc"]:
            cmd += ["--esc", ",".join(s["esc"])]
        if S.scenario(s):
            cmd += ["--scenario", S.scenario(s)]
        if s["budget"]:
            cmd += ["--budget", str(s["budget"] * 60)]
        if not s["polish"]:
            cmd += ["--no-polish"]
        if s["cpu"]:
            cmd += ["--cpu"]
        return cmd

    def _limited(self, job: str | None, workers: int = 0) -> dict:
        return {"FARM_LIMITS": str(self.root / "limits.json"), "FARM_LIMIT_SHARES": str(workers or self.settings(job)["workers"])}

    def _process(self, job: str, cmd: list[str], env: dict) -> int:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", **self._limited(job), **env}
        with (self.folder(job) / "log.txt").open("ab") as log:
            log.write(f"\n== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd[2:])}\n".encode())
            log.flush()
            # the pipe is never written: when the app dies it closes, and the run pauses itself with its checkpoint
            self.proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdin=subprocess.PIPE, stdout=log,
                                         stderr=subprocess.STDOUT, creationflags=HIDDEN)
            try:
                while True:
                    try:
                        return self.proc.wait(3)
                    except subprocess.TimeoutExpired:
                        self.sample(job)
            finally:
                self.proc.stdin.close()

    def _measure(self, s: dict) -> None:
        cmd = [python(), "-B", str(REPO / "tools" / "measure_speed.py"), "--hero", s["hero"], "--spec", s["spec"], "--top", str(s["top"]),
               "--targets", str(s["targets"]), "--pool", s["pool"], "--workers", str(s["workers"]), "--data", str(self.root / "cache"),
               "--scenario", S.scenario(s), "--watch-stdin", *(["--cpu"] if s["cpu"] else [])]
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", **self._limited(None, s["workers"])}
        log = self.root / "speed.log"
        self.limits_at = self.limits()
        with log.open("wb") as f:
            with self.lock:
                self.proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdin=subprocess.PIPE, stdout=f, stderr=subprocess.STDOUT, creationflags=HIDDEN)
            code = self.proc.wait()
        rows = log.read_text(encoding="utf-8", errors="replace").splitlines()
        if code == 0 and self.limits_at is None:
            self.measure_note = "Speed not measured: the load limits were changed on the way"
        elif code == 0:
            self.forecast.learn_measure(s, json.loads(next(r for r in reversed(rows) if r.startswith("{"))))
        elif self.proc.stdin.closed:  # a run came first
            with self.lock:
                if not self.closing and any(self.state(j)["status"] == "queued" for j in self.ids()):
                    self.to_measure.insert(0, s)
        else:
            self.measure_note = "Speed not measured: " + (next((r for r in reversed(rows) if "Error" in r or "failed" in r), f"code {code}"))[:300]

    def _run(self, job: str) -> None:
        folder = self.folder(job)
        if not self._finished(job):
            (folder / "request-stop").unlink(missing_ok=True)
            self.pace.pop(job, None)
            self.polish_from.pop(job, None)
            old = self.state(job)
            if not old["seconds"] and old.get("total"):  # what the forecast said before the start
                plan = self.forecast.predict(self.settings(job), old["total"])
                self.put(job, forecast=plan and {k: plan[k] for k in ("seconds", "source", "fights")})
            began = time.time()
            self.limits_at = self.limits()
            self.put(job, status="running", note="", began=began)
            code = self._process(job, self.command(job), {})
            spent = self.state(job)["seconds"] + time.time() - began
            self.put(job, seconds=spent, began=None)
            run = read(folder / "runtime.json", {}) or {}
            if code == 2 and run.get("status") == "preflight-failed":
                self.put(job, status="failed", note="The graphics card failed the accuracy check, the run did not start. Details are in the log.")
                return
            if code or run.get("status") not in ("complete", "stopped"):
                self.put(job, status="failed", note=self._error(job) or f"The run stopped with an error (code {code}).")
                return
            if self.state(job).get("cancel"):
                return
            if run["status"] == "stopped" and self.state(job).get("relaunch") and not (run.get("result") or {}).get("errors") and not self.closing:
                ahead = [self.state(j)["order"] for j in self.ids() if self.state(j)["status"] == "queued"]
                self.put(job, status="queued", relaunch=False, note="", order=min([time.time(), *ahead]) - 1)
                return
            if run["status"] == "stopped":
                errors = (run.get("result") or {}).get("errors")
                self.put(job, status="failed" if errors else "paused",
                         note=f"Errors in the run: {errors}. Details are in the log." if errors else "The place is saved.")
                return
            polish = (run.get("result") or {}).get("polish") or {}
            self.put(job, polish=polish, note=f"Polishing failed, the scan's result is shown: {polish['error']}" if polish.get("error") else "")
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
               "FARM_SCENARIO": S.scenario(s), "FARM_TARGETS": str(s["targets"]), "FARM_LEVEL": str(s["level"]), "FARM_ESC_POINTS": str(S.esc_points(s)), "FARM_ESC": ",".join(s["esc"]), f"{upper}_SPEC": s["spec"], f"{upper}_TOP": str(s["top"]), f"{upper}_FARM": str(result)}
        t0 = time.time()
        code = self._process(job, [python(), "-B", str(REPO / "tools" / f"{tool}_html_enrich.py"), str(s["shown"])], env)
        if code or not (folder / "enriched.json").exists():
            self.put(job, status="failed", note="The run is done, but its report was not built: " + (self._error(job) or f"code {code}"))
            return
        spent = time.time() - t0
        state = self.put(job, status="done", finished=time.time(), seconds=self.state(job)["seconds"] + spent)
        run = read(folder / "runtime.json", {}) or {}
        device = (((run.get("meta") or {}).get("hybrid")) or {}).get("name", "")
        if self.limits_at is None:
            return  # one speed under several limits says nothing
        try:
            self.forecast.learn_run(s, run.get("N") or 0, run.get("result") or {}, spent, device, state.get("forecast"), state["seconds"])
        except Exception as exc:  # a forecast never spoils a finished run
            print(f"speed of {job} not learned: {type(exc).__name__}: {exc}", flush=True)

    def _error(self, job: str) -> str:
        """The last exception line of the log."""
        rows = [r.strip() for r in self.log(job, 8000).splitlines()]
        found = [r for r in rows if re.match(r"^(?:[A-Za-z_.]*(?:Error|Exception|Exit)\b|GPU parity)", r)]
        return found[-1][:400] if found else ""
