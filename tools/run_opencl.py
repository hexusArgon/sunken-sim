"""Run a full farm job locally with every fight on OpenCL from the command line (the app, docs/app.md, starts it too).

    .venv-dml\\Scripts\\python.exe tools\\run_opencl.py --hero priest --spec shadow --top 80
    .venv-dml\\Scripts\\python.exe tools\\run_opencl.py --hero mage --spec frost --top 100

Every class and spec (farm/hybrid/opencl_route.py).  Data (checkpoints,
results, runtime.json) go to sunken-sim-runs/<hero>-<spec>-opencl-top<N>/.  Running the same command again resumes
from the checkpoint.  To pause: create a file named request-stop in that
folder (or press Ctrl+C); the checkpoint is kept.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def wait_stdin_closed() -> bool:
    """Block until the other end of the stdin pipe is gone; False when that cannot be told."""
    if os.name != "nt":
        while os.read(0, 4096):
            pass
        return True
    # No blocking read on Windows: the worker processes look at the same pipe when they start and would wait for it.
    import ctypes
    import msvcrt

    peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
    peek.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_uint32] + [ctypes.c_void_p] * 3
    handle = msvcrt.get_osfhandle(0)
    while peek(handle, None, 0, None, None, None):
        time.sleep(1)
    return ctypes.get_last_error() == 109  # ERROR_BROKEN_PIPE


def set_hero(job: dict) -> None:
    """Level, ESC points and the item table of the run for this process and its workers (sunken_sim/esc.py). A run begun
    before 25 December 2026 has no pool_targets: its items came from the table of five targets, and it goes on with them."""
    points = job.get("esc_points", -1)
    for name, value in (("FARM_LEVEL", job.get("level", 15)), ("FARM_ESC_POINTS", "" if points < 0 else points), ("FARM_ESC", job.get("esc", "")),
                        ("FARM_TARGETS", job.get("pool_targets", 5))):
        os.environ[name] = str(value)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero", required=True, choices=("mage", "priest", "shaman", "paladin", "druid", "berserker", "death_knight", "demon_hunter", "dragon_sentinel", "feral_druid", "hunter", "monk", "necromancer", "warrior", "rogue", "siren", "tidewarrior", "tinker", "warlock", "windmaster", "witch_doctor"))
    ap.add_argument("--spec", required=True)
    ap.add_argument("--top", type=int, default=80)
    ap.add_argument("--preset", default="",
                    help="catalog preset, e.g. force:I0BR+I04F = the top-N pool with these items always worn; "
                         "add:CODE+CODE = the top-N pool plus these items (one run only)")
    ap.add_argument("--add", default="", help="items and talents added to the top-N pool, CODE+CODE")
    ap.add_argument("--force", default="", help="items every build wears, CODE+CODE (at most 5)")
    ap.add_argument("--ban", default="", help="items, talents and glyphs left out, CODE+CODE")
    ap.add_argument("--drop", default="", help="like --ban, but nothing takes the free places in the top N: what is switched off "
                                               "during a run (the same command with more --drop goes on with the run, farm/switch_off.py)")
    ap.add_argument("--level", type=int, default=15, help="hero level, 1..15")
    ap.add_argument("--esc-points", type=int, default=-1, help="ESC points to spend (default: 2 per level)")
    ap.add_argument("--esc", default="", help="ESC stats the points may go to, comma separated (default: all; sunken_sim/esc.py)")
    ap.add_argument("--pool", default="mixed", choices=("mixed", "shop", "drop"), help="where the items come from")
    ap.add_argument("--workers", type=int, default=1, help="worker processes, each with its own OpenCL context")
    ap.add_argument("--span", type=int, default=1 << 20,
                    help="chunks per task of a worker")
    ap.add_argument("--targets", type=int, default=5)
    ap.add_argument("--name", default="", help="data folder name (default <hero>-<spec>-opencl-top<N>)")
    ap.add_argument("--data", default="", help="explicit data folder (overrides --name)")
    ap.add_argument("--budget", type=float, default=0.0, help="pause with checkpoint after this many seconds")
    ap.add_argument("--scenario", default="", choices=("", "boss", "moving", "boss,moving"),
                    help="count what items give only against a boss / to a moving hero (default: neither, the dummies)")
    ap.add_argument("--watch-stdin", action="store_true",
                    help="pause with checkpoint when stdin closes (the app that started the run is gone)")
    ap.add_argument("--cpu", action="store_true", help="the processor counts a part of the scan too (farm/hybrid/cpu.py)")
    ap.add_argument("--no-polish", action="store_true",
                    help="skip the last stage (local search over all items, talents, glyphs and points)")
    args = ap.parse_args()
    from farm.catalog import own_preset
    from farm.hybrid.opencl_route import SPECS

    own = own_preset(*([c for c in raw.split("+") if c] for raw in (args.add, args.force, args.ban, args.drop)))
    if own and args.preset:
        ap.error("--preset and --add/--force/--ban/--drop do not go together")
    args.preset = args.preset or own

    if (args.hero, args.spec) not in SPECS:
        ap.error(f"no OpenCL engine for {args.hero}/{args.spec}")
    from farm import admission as A

    gate = A.policy({"hero": args.hero})
    # bare-top50 runs get their own folder: an old bare-top10 job.json in the same folder would be resumed as is
    name = args.name or f"{args.hero}-{args.spec}-opencl-top{args.top}" + ("-gate50" if gate == A.BARE50 else "") \
        + (f"-{args.scenario.replace(',', '-')}" if args.scenario else "")
    if args.pool != "mixed":
        name += "" if args.name else f"-{args.pool}"
    data = Path(args.data) if args.data else REPO.parent / "sunken-sim-runs" / name
    data.mkdir(parents=True, exist_ok=True)
    os.environ["FARM_DATA"] = str(data)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"

    if args.cpu:
        os.environ.update(FARM_CPU="1", FARM_WORKERS=str(args.workers))

    from farm.catalog import load
    from farm.hybrid import runner as H

    job_path = data / "job.json"
    job = json.loads(job_path.read_text(encoding="utf-8")) if job_path.exists() else None
    set_hero(job or dict(level=args.level, esc_points=args.esc_points, esc=args.esc, pool_targets=args.targets))
    if job and (job.get("preset") or "") != args.preset and args.drop:
        from farm.switch_off import convert

        job = convert(job, args.preset)
        job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    if job is None:
        space, _items = load(args.hero, args.spec, args.pool, args.preset or None, args.top)
        job = dict(id=data.name, worker="local-hybrid", hero=args.hero, spec=args.spec, pool=args.pool, top=args.top,
                   targets=args.targets, pool_targets=args.targets, start=0, end=space.total - 1, admission_policy=gate,
                   backend="opencl", preset=args.preset or None)
        if args.scenario:
            job["scenario"] = args.scenario
        if args.level != 15 or args.esc_points >= 0 or args.esc:
            job.update(level=args.level, esc_points=args.esc_points, esc=args.esc)
        job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    job.update(fire_cl_workers=args.workers, fire_cl_span=args.span, polish=not args.no_polish)
    total = int(job["end"]) - int(job["start"]) + 1
    state = {"status": "starting", "pid": os.getpid(), "job": job, "N": total, "started_unix": time.time()}
    box = {"stop": False}
    lock = threading.Lock()

    from farm.paths import atomic_write

    def save():
        # Status file only: a reader holding runtime.json (Windows then denies the replace) must never stop the job.
        try:
            atomic_write(data / "runtime.json", json.dumps(state, ensure_ascii=False, indent=2))
        except Exception as exc:
            print(f"runtime.json not updated: {type(exc).__name__}: {exc}", flush=True)

    def tick(value):
        try:
            _tick(value)
        except Exception as exc:  # progress reporting never stops the farm job
            print(f"status update skipped: {type(exc).__name__}: {exc}", flush=True)

    def _tick(value):
        with lock:
            state["updated_unix"] = time.time()
            if isinstance(value, dict) and "scan" in value:
                state["scan"] = value["scan"]
                return  # the status text comes right after it
            if isinstance(value, dict):
                state["meta"] = value
            else:
                text = str(value)
                state["status_text"] = text
                m = re.search(r"counted\s+([0-9   ]+)", text)
                if m:
                    state["done"] = int("".join(c for c in m.group(1) if c.isdigit()))
                print(text.splitlines()[0] if text else text, flush=True)
            state["status"] = "running"
            save()

    began = time.time()

    def watch():
        while not box["stop"]:
            if (data / "request-stop").exists():
                print("request-stop found: pausing with checkpoint", flush=True)
                box["stop"] = True
            if args.budget and time.time() - began > args.budget:
                print("time budget reached: pausing with checkpoint", flush=True)
                box["stop"] = True
            time.sleep(1)

    threading.Thread(target=watch, daemon=True).start()
    if args.watch_stdin:
        def orphan():
            if wait_stdin_closed():
                print("the app is closed: pausing with checkpoint", flush=True)
                box["stop"] = True

        threading.Thread(target=orphan, daemon=True).start()
    print(f"{args.hero} {args.spec} Top-{args.top}: {total:,} chunks -> {data}", flush=True)
    from farm import admission as A
    from farm.hybrid import mage_cl

    try:
        checked = mage_cl.preflight(dict(job, admission_policy=A.policy(job)))
    except Exception as exc:
        checked = dict(ok=False, reason=f"{type(exc).__name__}: {exc}")
    if not checked.get("ok"):
        state.update(status="preflight-failed", preflight=checked)
        save()
        print(f"GPU parity preflight failed, not running: "
              f"{json.dumps(checked, ensure_ascii=False, default=str)[:2000]}", flush=True)
        return 2
    print(f"GPU parity preflight: exact on {checked.get('name')} ({checked.get('seconds')} s)", flush=True)
    # the parity check above runs on the fixtures' own scenario; the engines of the run are built after this line
    if job.get("scenario"):
        os.environ["FARM_SCENARIO"] = job["scenario"]
    else:
        os.environ.pop("FARM_SCENARIO", None)
    t0 = time.time()
    try:
        result = H.run_job(dict(job, checked=checked), box, tick)
    except KeyboardInterrupt:
        box["stop"] = True
        state["status"] = "interrupted"
        save()
        print("interrupted; the last checkpoint is kept", flush=True)
        return 1
    state.update(result=result, status="complete" if result.get("left") == 0 and not result.get("errors")
                 and not (result.get("polish") or {}).get("stopped") else "stopped",
                 finished_unix=time.time(), wall_hours=round((time.time() - t0) / 3600, 3))
    save()
    print(json.dumps(result, ensure_ascii=False), flush=True)
    print(f"wall {(time.time() - t0) / 3600:.2f} h", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
