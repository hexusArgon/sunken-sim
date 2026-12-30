"""How long a run takes on this computer, and how many fights it holds.

A run is: start (parity check, worker processes) + every item sextuple (row_s each) + the refinement of the sextuples the
gate lets in (refine_s each) + the polishing stage + the report. The per-unit times come, best first, from
  run      a finished run of the same spec on this computer,
  measure  tools/measure_speed.py for the spec (a sample of about half a minute),
  near     the same spec with another number of targets, scaled,
  rough    another spec's numbers: how much slower or faster this computer is than the reference table
           (app/static/speed_reference.json, all 59 specs on one machine) by the specs known here.
Every finished run is compared with its forecast; the spread shown to the user comes from those comparisons.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import threading
from pathlib import Path

from app import settings as S
from farm import limits
from farm.paths import atomic_write

REPO = Path(__file__).resolve().parents[1]
UNITS = ("row_s", "refine_s", "launch_s", "fight_s", "preflight_s", "start_s")
SHARED = ("mage_cl.py", "class_cl.py", "incoming_cl.py", "attack_procs_cl.py")  # kernels' common parts
HELP = {"scan": 0.2, "rest": 0.65}  # the processor's part of the speed when it was not measured (docs/opencl.md, the table of 2026-12-26)
SPREAD = {"run": 1.12, "measure": 1.3, "near": 1.6, "rough": 2.2}  # before there are runs to compare with


def reference() -> dict:
    path = S.STATIC / "speed_reference.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"specs": {}, "targets": {}, "polish": {}}


def code_of(hero: str) -> str:
    """Speeds of an older kernel are worth nothing."""
    h = hashlib.sha256()
    for name in (f"{hero}_cl.py", *SHARED):
        path = REPO / "farm" / "hybrid" / name
        if path.exists():
            h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def refined(rows: float, ref: dict) -> float:
    """Sextuples the gate lets in among the first rows: record values grow with the logarithm of the sample."""
    if rows <= 50:
        return max(0.0, rows)
    a, b = ref.get("gate", (50.0, 100.0))
    return min(rows, max(50.0, a + b * math.log(rows / 50)))


class Forecast:
    def __init__(self, root: Path) -> None:
        self.path = Path(root) / "speed.json"
        self.ref = reference()
        self.lock = threading.RLock()
        self.codes: dict[str, str] = {}
        self.load = dict(limits.FULL)  # the user's limits; the stored numbers are those without any
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}
        self.data.setdefault("device", "")
        self.data.setdefault("specs", {})
        self.data.setdefault("runs", [])

    # ---- what is known
    @staticmethod
    def key(s: dict) -> str:
        return f"{s['hero']}/{s['spec']}/{s['targets']}/{int(s['boss'])}{int(s['moving'])}/{s['workers']}{'/cpu' if s.get('cpu') else ''}"

    def _code(self, hero: str) -> str:
        if hero not in self.codes:
            self.codes[hero] = code_of(hero)
        return self.codes[hero]

    def _known(self) -> dict[str, dict]:
        return {k: v for k, v in self.data["specs"].items() if v["code"] == self._code(k.split("/")[0])}

    def measured(self) -> list[str]:
        """hero/spec of every spec with its own numbers here."""
        with self.lock:
            return sorted({"/".join(k.split("/")[:2]) for k in self._known()})

    def _scale(self, targets: int) -> float:
        """Cost of a fight against so many targets, against five."""
        table = {int(k): v for k, v in self.ref.get("targets", {}).items()} or {5: 1.0}
        if targets in table:
            return table[targets]
        low, high = max((t for t in table if t < targets), default=None), min((t for t in table if t > targets), default=None)
        if low is None or high is None:
            return table[high if low is None else low]
        return table[low] + (table[high] - table[low]) * (targets - low) / (high - low)

    def units(self, s: dict) -> tuple[dict, str] | None:
        with self.lock:
            known = self._known()
        own = known.get(self.key(s))
        if own:
            return own, own["source"]
        near = [(k.split("/"), v) for k, v in known.items() if k.startswith(f"{s['hero']}/{s['spec']}/")]
        if near:
            parts, v = min(near, key=lambda x: (abs(int(x[0][2]) - s["targets"]), x[0]))
            k = self._scale(s["targets"]) / self._scale(int(parts[2]))
            return {**v, **{u: v[u] * k for u in ("row_s", "refine_s", "fight_s")}}, "near"
        base = self.ref["specs"].get(f"{s['hero']}/{s['spec']}")
        power = self.power(known)
        if base is None or power is None:
            return None
        k = self._scale(s["targets"])
        return {u: base[u] * power[u] * (k if u in ("row_s", "refine_s", "fight_s") else 1.0) for u in UNITS}, "rough"

    def power(self, known: dict | None = None) -> dict | None:
        """Time of this computer against the reference, per unit: the median over the specs known here."""
        if known is None:
            with self.lock:
                known = self._known()
        rows: dict[str, list[float]] = {u: [] for u in UNITS}
        for key, v in known.items():
            hero, spec, targets, *_ = key.split("/")
            base = self.ref["specs"].get(f"{hero}/{spec}")
            if base:
                for u in UNITS:
                    k = self._scale(int(targets)) if u in ("row_s", "refine_s", "fight_s") else 1.0
                    rows[u].append(math.log(max(v[u], 1e-12) / max(base[u] * k, 1e-12)))
        if not rows["row_s"]:
            return None
        return {u: math.exp(statistics.median(x)) for u, x in rows.items()}

    def slower(self, s: dict) -> dict:
        """How many times longer each unit takes under the limits of the load."""
        card, own = self.load["gpu"] / 100, 0.0
        help_ = {"scan": 0.0, "rest": 0.0}
        if s.get("cpu"):
            most = max(1, (os.cpu_count() or 2) - 1)
            own = limits.working(most, self.load["cpu"]) / most
            help_ = dict(HELP)
            with self.lock:
                known = self._known()
            both, alone = known.get(self.key({**s, "cpu": True})), known.get(self.key({**s, "cpu": False}))
            if both and alone:
                for part, unit in (("scan", "row_s"), ("rest", "refine_s")):
                    help_[part] = min(0.95, max(0.02, 1 - both[unit] / max(alone[unit], 1e-12)))
        k = {part: 1 / ((1 - h) * card + h * own) for part, h in help_.items()}
        return {"row_s": k["scan"], "refine_s": k["rest"], "launch_s": k["rest"], "fight_s": k["rest"], "preflight_s": 1.0, "start_s": 1.0}

    # ---- the forecast
    def predict(self, s: dict, total: int) -> dict | None:
        got = self.units(s)
        if got is None:
            return None
        u, source = got
        slow = self.slower(s)
        u = {**u, **{unit: u[unit] * slow[unit] for unit in UNITS}}
        polish = {**self.ref.get("polish", {"fights": 1.0e6, "launches": 17000}), **u.get("polish", {})}
        gate = refined(total, self.ref) * u.get("gate_k", 1.0)
        parts = {
            "start": u["preflight_s"] + u["start_s"],
            "scan": total * u["row_s"],
            "refine": gate * u["refine_s"],
            "polish": polish["launches"] * u["launch_s"] + polish["fights"] * u["fight_s"] if s["polish"] else 0.0,
            "report": u.get("report_s", 3 * u["preflight_s"] + s["shown"] * 3 * 200 * u["fight_s"] + 5),
        }
        seconds = sum(parts.values())
        wide = self.spread(source)
        fights = total + gate * u.get("refine_fights", self.ref.get("refine_fights", 1000)) + (polish["fights"] if s["polish"] else 0)
        return {"seconds": seconds, "low": seconds / wide, "high": seconds * wide, "source": source, "parts": parts,
                "fights": round(fights), "total": total}

    def spread(self, source: str) -> float:
        """How far runs ended from forecasts of this kind: about nine in ten lie within seconds/x .. seconds*x."""
        with self.lock:
            off = sorted(abs(math.log(r["actual"] / r["seconds"])) for r in self.data["runs"] if r["source"] == source)
        if len(off) < 4:
            return SPREAD[source]
        return min(4.0, max(1.05, math.exp(off[min(len(off) - 1, math.ceil(0.9 * len(off)) - 1)])))

    def spent(self, s: dict, forecast: dict, done: int) -> float:
        """The scan's time for the first `done` sextuples by the same model."""
        p = forecast["parts"]
        share = refined(done, self.ref) / max(refined(forecast["total"], self.ref), 1e-9)
        return p["scan"] * done / max(forecast["total"], 1) + p["refine"] * share

    def left(self, s: dict, forecast: dict, first: tuple[float, int] | None, now: float, done: int) -> float:
        """Seconds to the end of a scan at `done`, the model corrected by its own pace since the first sample."""
        rest = self.spent(s, forecast, forecast["total"]) - self.spent(s, forecast, done)
        if first and done > first[1]:
            model = self.spent(s, forecast, done) - self.spent(s, forecast, first[1])
            real = now - first[0]
            if model > 0 and real >= 20:
                rest *= min(20.0, max(0.05, real / model))
        return rest + forecast["parts"]["polish"] + forecast["parts"]["report"]

    # ---- learning
    def _save(self) -> None:
        atomic_write(self.path, json.dumps(self.data, ensure_ascii=False, indent=1))

    def learn_measure(self, s: dict, m: dict) -> None:
        with self.lock:
            self._device(m["device"])
            slow = self.slower(s)
            self.data["specs"][self.key(s)] = {**{u: float(m[u]) / slow[u] for u in UNITS}, "refine_fights": m["refine_fights"],
                                               "code": self._code(s["hero"]), "source": "measure"}
            self._save()

    def _device(self, name: str) -> None:
        if name and name != self.data["device"]:  # another video card: start over
            self.data.update(device=name, specs={}, runs=[])

    def learn_run(self, s: dict, total: int, result: dict, report_s: float, device: str, forecast: dict | None, actual: float) -> None:
        """Numbers of a run that went from start to end without a pause."""
        t = result.get("timing") or {}
        if t.get("resumed") or t.get("rows") != total or not t.get("refined"):
            return
        with self.lock:
            self._device(device)
            got = self.units(s)
            old = dict(got[0]) if got else {u: 0.0 for u in UNITS}
            workers = max(1, s["workers"])
            refine = t["refine_s"] / workers
            idle = max(0.0, t["scan_s"] - refine - t["bare_s"] / workers)  # the workers' start and the passing of spans
            start = min(old.get("start_s") or t["first_s"], idle)
            scan = t["bare_s"] / workers + idle - start
            new = {**{u: old.get(u, 0.0) for u in UNITS}, "row_s": scan / total, "refine_s": refine / t["refined"],
                   "preflight_s": t["preflight_s"], "start_s": start, "report_s": report_s,
                   "gate_k": t["refined"] / max(refined(total, self.ref), 1.0),
                   "refine_fights": round((t["fights"] - total) / t["refined"]), "code": self._code(s["hero"]), "source": "run"}
            p = result.get("polish") or {}
            if p.get("fights") and not p.get("stopped"):
                guess = p["launches"] * new["launch_s"] + p["fights"] * new["fight_s"]
                if guess > 0:
                    new["launch_s"] *= p["seconds"] / guess
                    new["fight_s"] *= p["seconds"] / guess
                else:
                    new["fight_s"] = p["seconds"] / p["fights"]
                new["polish"] = {"fights": p["fights"], "launches": p["launches"]}
            elif old.get("polish"):
                new["polish"] = old["polish"]
            slow, polished = self.slower(s), bool(p.get("fights") and not p.get("stopped"))
            for unit in ("row_s", "refine_s", *(("launch_s", "fight_s") if polished else ())):  # the others are known without limits
                new[unit] /= slow[unit]
            self.data["specs"][self.key(s)] = new
            if forecast:
                self.data["runs"] = (self.data["runs"] + [{"key": self.key(s), "source": forecast["source"], "seconds": round(forecast["seconds"], 1),
                                                           "actual": round(actual, 1), "total": total}])[-200:]
            self._save()


_TOTALS: dict[tuple, int] = {}
_LOAD = threading.Lock()


def _size_key(s: dict) -> tuple:
    return (s["hero"], s["spec"], s["pool"], tuple(s["add"]), tuple(s["force"]), tuple(s["ban"]), s["top"], s["level"], s["targets"], tuple(c for c in s["gone"] if c in S.data()["items"]))


def size(s: dict) -> dict:
    """The run's own items and the number of sextuples (talents, glyphs and points do not change it)."""
    from farm.catalog import load, own_preset

    with _LOAD:  # the catalog's cache is not made for two threads
        space, _items = load(s["hero"], s["spec"], s["pool"], own_preset(s["add"], s["force"], s["ban"], [c for c in s["gone"] if c in S.data()["items"]]) or None, s["top"], s["level"], s["targets"])
    _TOTALS[_size_key(s)] = space.total
    return {"total": space.total, "items": sorted(p.code for p in space.pieces)}


def total_of(s: dict) -> int:
    """Number of sextuples; for a further spec with the same settings the size of the first one (they differ by percents)."""
    key = _size_key(s)
    if key in _TOTALS:
        return _TOTALS[key]
    alike = [v for k, v in _TOTALS.items() if k[2] == s["pool"] and k[6] == s["top"] and [len(x) for x in (*k[3:6], k[9])] == [len(x) for x in (*key[3:6], key[9])]]
    return int(statistics.median(alike)) if alike else size(s)["total"]
