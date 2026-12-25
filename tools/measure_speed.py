"""How fast this computer runs one specialization: a short sample of a real run, for the time forecast (app/forecast.py).

    python tools/measure_speed.py --hero warrior --spec fury --top 150

The sample uses the run's own worker processes, spans and kernels: spans spread over the whole item space (the scan), the
full refinement of its strongest sextuples, and batches of dressed builds (the polishing stage). The last line of the
output is one JSON object.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
SCAN_S, LONGEST = 12.0, 60.0  # seconds of one sample: at least, at most


# ---- in the workers
def warm(_i: int) -> int:
    from farm.hybrid import mage_cl

    if mage_cl._worker_engine() is None:
        raise RuntimeError(mage_cl._ENGINE_NOTE)
    time.sleep(0.2)  # let every worker take one
    return os.getpid()


def strongest(start: int, stop: int) -> list[tuple[float, int]]:
    from farm.hybrid import mage_cl

    dps, _group, _status = mage_cl._worker_engine().bare(start, stop - start)
    return [(float(dps[j]), start + int(j)) for j in dps.argsort()[-4:]]


def refine(chunks: list) -> list[tuple]:
    """The sets are refined side by side, as in a run (mage_cl._admit)."""
    from farm import runner as R
    from farm.hybrid import mage_cl
    from farm.hybrid.together import refine_many

    space, engine = R._SPACE, mage_cl._worker_engine()
    codes = [space.decode(c)[0] for c in chunks]
    out = []
    for own, (value, error) in zip(codes, refine_many(engine, [
            (chunk, tuple(R._ITEMS[c] for c in own), space.talents, space.glyphs, space.picks_without, space.picks_with, space.glyph_picks)
            for chunk, own in zip(chunks, codes)])):
        if error is not None:
            raise error
        _dps, talents, glyphs, points, fights = value
        if not isinstance(points, dict):
            points = dict(zip(("crit", "potency", "luck", "mastery"), points))
        out.append((own, tuple(talents), tuple(glyphs), points, fights))
    return out


def batches(builds: list, sizes: tuple) -> list[float]:
    """Seconds of one launch of explicit builds, as the polishing stage makes them."""
    from farm.hybrid import mage_cl
    from sunken_sim.esc import ESC_ATTRS

    engine = mage_cl._worker_engine()
    out = []
    for n in sizes:
        rows = [builds[i % len(builds)] for i in range(n)]
        args = ([engine.picks_of(list(b[0])) for b in rows], [engine.talent_mask(b[1]) for b in rows],
                [engine.glyph_mask(b[2]) for b in rows], [[int(b[3].get(a, 0)) for a in ESC_ATTRS] for b in rows])
        engine.pick(*args)
        t0 = time.perf_counter()
        for _ in range(3):
            engine.pick(*args)
        out.append((time.perf_counter() - t0) / 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--top", type=int, default=150)
    ap.add_argument("--targets", type=int, default=5)
    ap.add_argument("--pool", default="mixed")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--span", type=int, default=131072)
    ap.add_argument("--scenario", default="")
    ap.add_argument("--data", default="", help="cache folder")
    ap.add_argument("--seconds", type=float, default=SCAN_S, help="length of each of the two samples")
    ap.add_argument("--cpu", action="store_true", help="with the processor's share, as run_opencl.py --cpu")
    ap.add_argument("--watch-stdin", action="store_true")
    args = ap.parse_args()
    if args.data:
        os.environ["FARM_DATA"] = args.data
    if args.cpu:
        os.environ.update(FARM_CPU="1", FARM_WORKERS=str(args.workers))
    os.environ["FARM_TARGETS"] = str(args.targets)  # the item pool of that number of targets
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    gone = {"stop": False}
    if args.watch_stdin:
        from run_opencl import wait_stdin_closed

        threading.Thread(target=lambda: gone.update(stop=wait_stdin_closed()), daemon=True).start()

    from farm import admission as A
    from farm.catalog import load
    from farm.hybrid import mage_cl
    from farm.runner import init_worker, source_map

    space, items = load(args.hero, args.spec, args.pool, None, args.top)
    os.environ.pop("FARM_SCENARIO", None)
    job = dict(hero=args.hero, spec=args.spec, pool=args.pool, top=args.top, targets=args.targets)
    t0 = time.monotonic()
    checked = mage_cl.preflight(job)
    if not checked["ok"]:
        print(f"GPU parity preflight failed: {checked}")
        return 2
    preflight_s = time.monotonic() - t0
    if args.scenario:
        os.environ["FARM_SCENARIO"] = args.scenario

    ctx = multiprocessing.get_context("spawn")
    slots = {"__policy__": A.policy(job)}
    for key in ("overall", "shop", "drop"):  # a gate nothing passes: the scan alone
        slots[key] = (ctx.Array("d", [float("inf")] * A.LIMITS[slots["__policy__"]]), ctx.Value("i", A.LIMITS[slots["__policy__"]]),
                      ctx.Array("q", list(range(-1, -1 - A.LIMITS[slots["__policy__"]], -1))))
    init = (space, items, source_map(items), args.hero, args.spec, args.targets, (slots, ctx.Lock()), ctx.Event())
    total, span = space.total, min(args.span, space.total)
    step = 0.6180339887498949  # golden-ratio sequence: any prefix covers the space evenly

    def place(i: int) -> tuple[int, int]:
        start = int((i * step) % 1.0 * (total - span + 1))
        return start, start + span

    def flood(fn, make, seconds: float, least: int):
        """Keep two tasks per worker in flight, as a run does; results and seconds per task.

        A kernel starts slowly: compilation, tables of powers and exponents that fill as fights ask for them. A run gets
        over that, so only the later half of the sample counts, and the sample goes on while its pace still grows."""
        out, i, pending, stamps = [], 0, set(), []
        began = time.monotonic()

        def pace() -> tuple[float, float]:
            """Seconds per task in the earlier and the later half of the time so far."""
            end = stamps[-1]
            middle = (began + end) / 2
            late = sum(t > middle for t in stamps)
            return (middle - began) / max(len(stamps) - late, 0.5), (end - middle) / max(late, 1)

        def enough() -> bool:
            spent = time.monotonic() - began
            if gone["stop"] or spent >= LONGEST:
                return bool(gone["stop"] or out)
            if spent < seconds or len(out) < least:
                return False
            early, late = pace()
            return early < 1.3 * late

        while not enough():
            while len(pending) < 2 * args.workers:
                pending.add(pool.submit(fn, *make(i)))
                i += 1
            ready, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            out += [f.result() for f in ready]
            stamps += [time.monotonic()] * len(ready)
        each = pace()[1] if out else 0.0
        for f in pending:
            f.cancel()
        wait(pending)
        return out, each

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=init_worker, initargs=init) as pool:
        t0 = time.monotonic()
        list(pool.map(warm, range(args.workers)))
        start_s = time.monotonic() - t0
        flood(mage_cl.eval_span, place, args.seconds / 4, args.workers)  # the launch size settles
        scans, scan_each = flood(mage_cl.eval_span, lambda i: place(i + 1000), args.seconds, 2 * args.workers)
        rows = sum(r["done"] - r["start"] for r in scans)
        best = [x for f in [pool.submit(strongest, *place(i + 7)) for i in range(16)] for x in f.result()]
        chunks = list(dict.fromkeys(c for _d, c in sorted(best, reverse=True)))[:48]
        groups, refine_each = flood(refine, lambda i: (chunks,), args.seconds, args.workers)
        built, refine_each = [b for g in groups for b in g], refine_each / len(chunks)
        small, large = pool.submit(batches, [b[:4] for b in built[:16]], (128, 2048)).result()
        if gone["stop"]:
            return 1
    per_fight = max((large - small) / (2048 - 128), 1e-9)
    print(json.dumps({
        "device": checked["name"], "total": total, "preflight_s": round(preflight_s, 3), "start_s": round(start_s, 3),
        "row_s": scan_each * len(scans) / rows, "refine_s": refine_each, "refine_fights": round(sum(b[4] for b in built) / len(built)),
        "launch_s": max(small - 128 * per_fight, 0.0), "fight_s": per_fight, "sampled_rows": rows, "sampled_builds": len(built)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
