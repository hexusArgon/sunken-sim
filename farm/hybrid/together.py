"""Several searches share the launches of the graphics card.

A search asks for a few fights, looks at them and asks for the next ones. A launch of ten fights takes as long as one of
thousands, so a search alone leaves the card idle. Here every search runs in a thread of its own; when all of them wait for
an answer, their requests go to the card as one launch. Each search sees exactly the values it would have seen alone.
"""
from __future__ import annotations

import threading

_HERE = threading.local()


def ask():
    """The shared queue of the search this thread belongs to, None outside of run_together."""
    return getattr(_HERE, "ask", None)


def run_together(jobs: list, answer) -> list:
    """Run the callables side by side. answer(requests) -> one reply per request, in the main thread; an exception there goes
    to every search that waits. Returns (result, None) or (None, exception) per job, in order."""
    if not jobs:
        return []
    lock = threading.Lock()
    ready = threading.Event()  # every search that is still going waits for an answer
    waiting: dict[int, object] = {}
    replies: dict[int, tuple] = {}
    wake = [threading.Event() for _ in jobs]
    out: list = [(None, None)] * len(jobs)
    alive = len(jobs)

    def work(i: int) -> None:
        nonlocal alive

        def request(what):
            wake[i].clear()
            with lock:
                waiting[i] = what
                if len(waiting) == alive:
                    ready.set()
            wake[i].wait()
            value, error = replies.pop(i)
            if error is not None:
                raise error
            return value

        _HERE.ask = request
        try:
            out[i] = (jobs[i](), None)
        except BaseException as exc:  # noqa: BLE001 - handed to the caller
            out[i] = (None, exc)
        finally:
            with lock:
                alive -= 1
                if len(waiting) == alive:
                    ready.set()

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(len(jobs))]
    for t in threads:
        t.start()
    while True:
        ready.wait()
        with lock:
            ready.clear()
            if not alive:
                break
            batch = sorted(waiting.items())
            waiting.clear()
        try:
            values = [(v, None) for v in answer([what for _i, what in batch])]
        except BaseException as exc:  # noqa: BLE001 - every search that waits gets it
            values = [(None, exc)] * len(batch)
        replies.update((i, v) for (i, _what), v in zip(batch, values))
        for i, _what in batch:
            wake[i].set()
    for t in threads:
        t.join()
    return out


class Sized:
    """Cuts launches so that one stays near `seconds` (the Windows watchdog stops a card after 2 s)."""

    def __init__(self, first: int = 2048, most: int = 1 << 16, seconds: float = 0.4) -> None:
        self.rows, self.most, self.seconds = first, most, seconds

    def note(self, n: int, spent: float) -> None:
        if n == self.rows or spent > 2 * self.seconds:
            self.rows = int(max(256, min(self.most, 2 * self.rows, n * self.seconds / max(spent, 1e-6))))


def refine_many(engine, jobs: list[tuple]) -> list:
    """engine.refine(*job) of every job, with shared launches: (result, None) or (None, exception) per job."""
    import time

    import numpy as np

    size = engine.__dict__.setdefault("_together", Sized())

    def answer(requests: list) -> list:
        flat = [(chunk, build, mode) for chunk, builds, mode in requests for build in builds]
        got = np.empty(len(flat))
        for mode in sorted({m for _c, _b, m in flat}):
            where = [k for k, f in enumerate(flat) if f[2] == mode]
            at = 0
            while at < len(where):
                part = where[at:at + size.rows]
                t0 = time.perf_counter()
                got[part] = engine.score_rows([flat[k][0] for k in part], [flat[k][1] for k in part], mode)
                size.note(len(part), time.perf_counter() - t0)
                at += len(part)
        out, at = [], 0
        for _chunk, builds, _mode in requests:
            out.append([float(v) for v in got[at:at + len(builds)]])
            at += len(builds)
        return out

    return run_together([lambda job=job: engine.refine(*job) for job in jobs], answer)
