"""How much of this computer a run may use: percent of the graphics card's time and of the processor's threads.

The app writes both numbers into one file (FARM_LIMITS names it); every process of a run looks at it twice a second, so a
change takes effect at once, without a restart. The card rests after each launch: at 60% a launch of 0.6 s is followed by 0.4 s
of nothing. The processor's helper (farm/hybrid/cpu.py) works with fewer threads. The numbers a run finds stay the same bits.

The kernels' own files must not change for this: a paused run is tied to their text (farm/admission.py configure). So the one
OpenCL call that starts a launch is replaced from outside (install), and the length of a scan's step is set from here.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

FULL = {"gpu": 100, "cpu": 100}
LOOK_S = 0.5     # how often the file is looked at
SLICE_S = 0.1    # a rest is slept in slices: a new limit counts at once
LONGER = 5.0     # a step may take so much longer because of its rests; a pause waits for a step
LONGER_CPU = 2.0  # the same with the processor's help: should the help end, the card gets the whole step, and Windows allows 2 s

_now = dict(FULL)
_stamp: object = None
_looked = -1e9
_base: tuple | None = None
_busy = 0.0          # the card's work since the last rest
_since = 0.0
_defer = False
helped = False       # the processor counts a part of the launches of this process
slept = 0.0          # seconds of rest so far


def path() -> Path | None:
    raw = os.environ.get("FARM_LIMITS", "").strip()
    return Path(raw) if raw else None


def clean(raw) -> dict:
    """Both limits, whole percents from 10 to 100; what is missing or wrong is no limit."""
    out = dict(FULL)
    for key in FULL:
        v = raw.get(key) if isinstance(raw, dict) else None
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v:
            out[key] = int(min(100, max(10, v)))
    return out


def now() -> dict:
    global _now, _stamp, _looked
    t = time.monotonic()
    if t - _looked >= LOOK_S:
        _looked = t
        file = path()
        try:
            stamp = (s := file.stat()).st_mtime_ns, s.st_size
            if stamp != _stamp:
                _now = clean(json.loads(file.read_text(encoding="utf-8")))
                _stamp = stamp
        except AttributeError:
            _now = dict(FULL)
        except FileNotFoundError:
            _now, _stamp = dict(FULL), None
        except (OSError, ValueError):  # in the middle of a replace: the next look will do
            pass
        _steps()
    return _now


def shares() -> int:
    """Processes of the run that use the card and the processor at the same time."""
    return max(1, int(os.environ.get("FARM_LIMIT_SHARES") or os.environ.get("FARM_WORKERS") or 1))


def card() -> float:
    """The part of the time this process may keep the card busy."""
    p = now()["gpu"]
    return 1.0 if p >= 100 else p / 100 / shares()


def _steps() -> None:
    """The scan aims at steps of a set length; the rests are inside them, and must not make the launches themselves shorter."""
    global _base
    scan = sys.modules.get("farm.hybrid.mage_cl")
    if scan is None or not hasattr(scan, "LONGEST_S") or path() is None:
        return
    if _base is None:
        _base = (scan.TARGET_LAUNCH_S, scan.LONGEST_S)
    k = longer(_now["gpu"])
    scan.TARGET_LAUNCH_S, scan.LONGEST_S = _base[0] * k, _base[1] * k


def longer(percent: int) -> float:
    """How much longer a step gets at this limit."""
    return 1.0 if percent >= 100 else min(100 * shares() / percent, LONGER_CPU if helped else LONGER)


def working(all_threads: int, percent: int, processes: int = 1) -> int:
    """How many of so many helper threads work at this limit. One of the computer's threads is taken by Python and the driver."""
    if percent >= 100:
        return all_threads
    return min(all_threads, max(1, (round((os.cpu_count() or 2) * percent / 100) - 1) // processes))


def threads(all_threads: int) -> int:
    return working(all_threads, now()["cpu"], shares())


# ---- the card's rests
def worked(began: float, seconds: float) -> None:
    global _busy, _since
    if not _busy:
        _since = began
    _busy += seconds


def owed() -> float:
    """Seconds the card still has to rest for the work since the last rest."""
    return max(0.0, _since + _busy / card() - time.perf_counter()) if _busy else 0.0


def rest() -> None:
    global _busy, slept
    began = time.perf_counter()
    while (left := owed()) > 0:
        time.sleep(min(left, SLICE_S))
    if _busy:
        slept += time.perf_counter() - began
    _busy = 0.0


class together:
    """Inside, launches do not rest one by one: the processor counts its part meanwhile, and the rest is taken at the end."""

    def __enter__(self):
        global _defer
        _defer = True

    def __exit__(self, *_exc):
        global _defer
        _defer = False
        rest()


def install() -> None:
    """From now on every launch of this process keeps to the card's limit."""
    try:
        import pyopencl as cl
    except ImportError:
        extra = str(Path(__file__).resolve().parents[1] / ".gpu-deps")
        if os.path.isdir(extra) and extra not in sys.path:
            sys.path.insert(0, extra)
        try:
            import pyopencl as cl
        except ImportError:
            return
    real = cl.enqueue_nd_range_kernel
    if getattr(real, "limited", False):
        return

    def launch(queue, *args, **more):
        if card() >= 1.0:
            return real(queue, *args, **more)
        t = time.perf_counter()
        event = real(queue, *args, **more)
        queue.finish()
        worked(t, time.perf_counter() - t)
        if not _defer:
            rest()
        return event

    launch.limited = True
    cl.enqueue_nd_range_kernel = launch
