"""Finished runs for the pages: the app's own and the reports made before it (app/old/*-enriched.json)."""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime
from pathlib import Path

from app import settings as S
from app.jobs import REPO, Queue, read
from tools.report_names import modern

OLD = REPO / "app" / "old"
OLD_PREFIX = "old-"
POOLS = ("mixed", "shop", "drop")


class Results:
    def __init__(self, queue: Queue, old: Path = OLD) -> None:
        self.queue, self.old = queue, Path(old)
        self.cache: dict[Path, tuple[float, dict]] = {}
        self.lock = threading.Lock()
        self.hidden_path = queue.root / "hidden.json"
        times = read(self.old / "run_times.json", {}) or {}
        self.old_times = {k: float(v["minutes"]) * 60 for k, v in times.items()}

    def old_files(self) -> dict[str, Path]:
        hidden = set(read(self.hidden_path, []) or [])
        out = {}
        for path in sorted(self.old.glob("*-enriched.json")):
            job = OLD_PREFIX + path.name[:-len("-enriched.json")]
            if job not in hidden:
                out[job] = path
        return out

    def full(self, job: str) -> dict:
        """The report as the pages read it."""
        path = self.old_files().get(job) if job.startswith(OLD_PREFIX) else self.queue.folder(job) / "enriched.json"
        if path is None or not path.exists():
            raise KeyError(job)
        return json.loads(modern(path.read_text(encoding="utf-8")))

    def _short(self, path: Path) -> dict:
        """Place 1 of every list."""
        stamp = path.stat().st_mtime
        with self.lock:
            hit = self.cache.get(path)
            if hit and hit[0] == stamp:
                return hit[1]
        data = json.loads(modern(path.read_text(encoding="utf-8")))
        pools = {}
        for pool in POOLS:
            rows = data["runs"].get(pool) or []
            if rows:
                best = max(rows, key=lambda r: float(r["dps"]))
                pools[pool] = {"dps": best["dps"], "sources": best["sources"], "items": [i["name"] for i in best["items"]]}
        out = {"pools": pools, "level": data["level"], "targets": data["targets"], "top": data.get("top"), "done": data["done"],
               "hero": data.get("hero"), "spec": data.get("spec")}
        with self.lock:
            self.cache[path] = (stamp, out)
        return out

    def summaries(self) -> list[dict]:
        rows = []
        for job in self.queue.ids():
            path = self.queue.root / job / "enriched.json"
            state = self.queue.state(job)
            if not path.exists() or state["status"] != "done":
                continue
            s = self.queue.settings(job)
            rows.append({**self._short(path), "id": job, "hero": s["hero"], "spec": s["spec"], "settings": s, "old": False,
                         "finished": state.get("finished") or path.stat().st_mtime, "seconds": state["seconds"]})
        for job, path in self.old_files().items():
            short = self._short(path)
            hero, spec = short["hero"], short["spec"]
            if not hero or not spec:  # the first pages did not write them
                m = re.fullmatch(r"old-([a-z_]+)-([a-z_]+)", job)
                hero, spec = m.group(1), m.group(2)
            rows.append({**short, "id": job, "hero": hero, "spec": spec, "old": True, "finished": self._date(path),
                         "seconds": self.old_times.get(f"{hero}-{spec}"),
                         "settings": {**S.DEFAULTS, "hero": hero, "spec": spec, "top": short["top"] or 150,
                                      "targets": short["targets"], "polish": False}})
        return sorted(rows, key=lambda r: -r["finished"])

    @staticmethod
    def _date(path: Path) -> float:
        """The day in the name of the run folder (…-1114/results/…): file times are the checkout's."""
        with path.open(encoding="utf-8") as f:
            head = f.read(4000)
        m = re.search(r'"farm_file": "[^"]*-(1[01])([0-3][0-9])[a-z]?/results/', head)
        when = datetime(2026, int(m.group(1)), int(m.group(2))) if m else datetime(2026, 11, 12)
        return when.timestamp()

    def remove(self, job: str) -> None:
        if job.startswith(OLD_PREFIX):  # the file belongs to the repository: only hidden here
            hidden = set(read(self.hidden_path, []) or []) | {job}
            self.hidden_path.write_text(json.dumps(sorted(hidden)), encoding="utf-8")
        else:
            self.queue.remove(job)
