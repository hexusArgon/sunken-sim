"""The processor's share of the scan: the class's own kernel, compiled for the CPU, counts part of every step.

The kernel text is OpenCL C; a short prelude makes it plain C, and `python -m ziglang cc` (a compiler that comes as a pip
package) builds a library from it once per kernel and set of options. A step of n item sets is cut in two: the card takes the
first part, the processor's threads the rest, in proportion to their measured speeds, so both finish together. The numbers are the
same bits: the kernel uses only basic float64 operations, contraction is off, and the first step is counted by both and
compared. Anything that goes wrong (no compiler, a blocked library, a different bit) switches the helper off, never the run.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

PIECE = 32  # sets a thread takes at a time
CHECK = 512  # sets of the first step both devices count

PRELUDE = r"""
#include <math.h>
typedef unsigned char uchar; typedef unsigned int uint; typedef unsigned long long ulong;
#define long long long
#define __kernel
#define __global
#define __local
#define __private
#define __constant const
#define OVER static __inline__ __attribute__((overloadable, always_inline))
OVER int min(int a, int b) { return b < a ? b : a; }
OVER int max(int a, int b) { return a < b ? b : a; }
OVER uint min(uint a, uint b) { return b < a ? b : a; }
OVER uint max(uint a, uint b) { return a < b ? b : a; }
OVER long min(long a, long b) { return b < a ? b : a; }
OVER long max(long a, long b) { return a < b ? b : a; }
OVER ulong min(ulong a, ulong b) { return b < a ? b : a; }
OVER ulong max(ulong a, ulong b) { return a < b ? b : a; }
OVER double min(double a, double b) { return b < a ? b : a; }
OVER double max(double a, double b) { return a < b ? b : a; }
OVER int clamp(int x, int a, int b) { return min(max(x, a), b); }
OVER double clamp(double x, double a, double b) { return min(max(x, a), b); }
OVER ulong clz(ulong x) { return x ? (ulong)__builtin_clzll(x) : 64; }
OVER uint clz(uint x) { return x ? (uint)__builtin_clz(x) : 32; }
OVER ulong popcount(ulong x) { return (ulong)__builtin_popcountll(x); }
OVER uint popcount(uint x) { return (uint)__builtin_popcount(x); }
static ulong as_ulong(double x) { union { double d; ulong u; } v; v.d = x; return v.u; }
static double as_double(ulong x) { union { double d; ulong u; } v; v.u = x; return v.d; }
#define inline  /* the compiler decides */
#define abs(x) ((x) < 0 ? -(x) : (x))
"""


def in_c(source: str, kernel: str) -> str:
    """The kernel's text as C with cpu_run(lo, hi, <the kernel's arguments>), which counts the sets lo..hi."""
    text = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)([uU]?)[lL]\b", r"\1\2LL", source)
    at = text.index(f"__kernel void {kernel}(")
    start = at + len(f"__kernel void {kernel}(")
    stop = text.index(")\n{", start)
    params = text[start:stop]
    for name in re.findall(r"\b[A-Z][A-Z_]+_ARGS\b", params):
        body = re.search(rf"#define {name}\b((?:.*\\\n)*.*)", text)[1].replace("\\\n", " ")
        params = params.replace(name, body)
    names = [re.search(r"(\w+)\s*$", p)[1] for p in params.split(",")]
    one = text[at:].split("\n}", 1)[0]
    if one.count("get_global_id(0)") != 1:
        raise RuntimeError(f"{kernel}: one get_global_id(0) expected")
    own = one.replace(f"__kernel void {kernel}(", "static void cpu_one(const int cpu_gid, ").replace("get_global_id(0)", "cpu_gid")
    # the other kernels are not needed: without the attribute they are dead functions
    rest = text[:at] + own + text[at + len(one):].replace("get_global_id(0)", "0")
    rest = re.sub(r"get_global_id\(0\)", "0", rest).replace("__kernel void", "static void")
    return (PRELUDE + rest + "\n#ifdef _WIN32\n__declspec(dllexport)\n#else\n__attribute__((visibility(\"default\")))\n#endif\n"
            + f"void cpu_run(const int cpu_lo, const int cpu_hi, {params})\n{{\n"
            + f"  for (int g = cpu_lo; g < cpu_hi; g++) cpu_one(g, {', '.join(names)});\n}}\n")


def library(source: str, kernel: str, options: list[str], folder: Path) -> Path:
    """The built library, from the cache when this text was built before."""
    text = in_c(source, kernel)
    flags = ["-O2", "-ffp-contract=off", "-fno-math-errno", "-shared", "-fvisibility=hidden", "-w", "-mcpu=native", "-fno-sanitize=undefined",
             *(o for o in options if o.startswith("-D"))]
    windows = sys.platform == "win32"
    name = hashlib.sha256("\0".join([text, *flags, sys.platform, os.environ.get("PROCESSOR_IDENTIFIER", "")]).encode()).hexdigest()[:20]
    path = folder / f"{name}.{'dll' if windows else 'so'}"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    src = folder / f"{name}.{os.getpid()}.c"
    out = folder / f"{name}.{os.getpid()}.tmp.{'dll' if windows else 'so'}"
    src.write_text(text, encoding="utf-8")
    try:
        cmd = [sys.executable, "-m", "ziglang", "cc", *flags, *([] if windows else ["-fPIC"]), "-o", str(out), str(src), *([] if windows else ["-lm"])]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if done.returncode or not out.exists():
            raise RuntimeError("the compiler said: " + (done.stderr or done.stdout)[-600:].strip())
        os.replace(out, path)
    finally:
        for p in (src, out, out.with_suffix(".pdb"), out.with_suffix(".lib")):
            try:
                p.unlink()
            except OSError:
                pass
    return path


def _calm() -> None:
    """The thread gives way to everything else on the computer."""
    if sys.platform == "win32":
        k = ctypes.windll.kernel32
        k.GetCurrentThread.restype = ctypes.c_void_p
        k.SetThreadPriority(ctypes.c_void_p(k.GetCurrentThread()), -2)
    else:
        try:
            os.nice(5)
        except OSError:
            pass


class Share:
    """The part of one step the threads are counting."""

    def __init__(self, n: int, outs: list[np.ndarray], args: list) -> None:
        self.n, self.outs, self.args = n, outs, args
        self.next, self.left, self.began, self.seconds = 0, n, time.perf_counter(), 0.0
        self.done = threading.Event()
        self.error: Exception | None = None
        if not n:
            self.done.set()


class Helper:
    """Threads that run the bare kernel of one engine."""

    def __init__(self, engine, kernel: str = "cls_bare", threads: int = 0) -> None:
        from farm.paths import data_dir

        path = library(engine.bare_source, kernel, engine.bare_options, data_dir() / "cache" / "native")
        self.run = getattr(ctypes.CDLL(str(path)), "cpu_run")
        self.run.restype = None
        self.last = []  # the kernel's "only", "pick" and "out_seen": every policy in one go
        if getattr(engine, "POLICIES", {}).get(engine.spec) is not None:
            self.last = [ctypes.c_int(-1)] + [ctypes.c_void_p(None)] * (2 if engine.SEEN_STEP else 0)
        self.threads = threads or max(1, (os.cpu_count() or 2) - 1)  # one thread stays for the card's driver and Python
        self.card = self.own = 0.0  # sets a second
        self.sets = 0
        self.checked = False
        self._cond = threading.Condition()
        self._share: Share | None = None
        for _ in range(self.threads):
            threading.Thread(target=self._work, daemon=True).start()

    # -- threads
    def _work(self) -> None:
        _calm()
        while True:
            with self._cond:
                while self._share is None or self._share.next >= self._share.n:
                    self._cond.wait()
                share = self._share
                lo = share.next
                hi = share.next = min(share.n, lo + PIECE)
            try:
                self.run(ctypes.c_int(lo), ctypes.c_int(hi), *share.args)  # ctypes lets the other threads run meanwhile
            except Exception as exc:
                share.error = exc
            with self._cond:
                share.left -= hi - lo
                if share.left <= 0:
                    share.seconds = time.perf_counter() - share.began
                    share.done.set()

    def start(self, start: int, n: int, targets: int, tables: list, kinds: tuple) -> Share:
        """Counts [start, start + n) in the background; tables are the kernel's table arguments on the host."""
        outs = [np.zeros(max(n, 1), dtype=k) for k in kinds]

        def c(a):
            if isinstance(a, np.ndarray):
                return ctypes.c_void_p(a.ctypes.data)
            return ctypes.c_longlong(int(a)) if isinstance(a, np.int64) else ctypes.c_double(float(a)) if isinstance(a, np.floating) else ctypes.c_int(int(a))

        args = [ctypes.c_longlong(start), ctypes.c_int(n), ctypes.c_int(targets), *map(c, tables), *map(c, outs)]
        args += self.last
        share = Share(n, outs, args)
        share.keep = tables
        with self._cond:
            self._share = share
            self._cond.notify_all()
        return share

    def part(self, n: int) -> int:
        """How many of n sets the processor should take."""
        if not self.checked:
            return min(n, CHECK)
        if not self.card or not self.own:
            return min(n // 8, 64 * self.threads)
        return int(n * self.own / (self.own + self.card)) // PIECE * PIECE

    def learn(self, card_sets: int, card_s: float, share: Share) -> None:
        for name, sets, s, least in (("card", card_sets, card_s, 0.02), ("own", share.n, share.seconds, 0.005)):
            if sets and s > least:
                rate, old = sets / s, getattr(self, name)
                setattr(self, name, rate if not old else old + 0.5 * (rate - old))
        self.sets += share.n


def helper(engine, kernel: str = "cls_bare") -> Helper | None:
    """The run's helper when FARM_CPU=1 asks for one, else None."""
    if os.environ.get("FARM_CPU", "") != "1":
        return None
    try:
        t = time.perf_counter()
        got = Helper(engine, kernel)
        print(f"processor helps: {got.threads} threads, its kernel ready in {time.perf_counter() - t:.1f} s", flush=True)
        return got
    except Exception as exc:
        print(f"the processor does not help, the card counts alone: {type(exc).__name__}: {exc}", flush=True)
        return None


def together(box: Helper, start: int, n: int, targets: int, tables: list, kinds: tuple, card) -> list[np.ndarray]:
    """The step [start, start + n) on both devices. card(start, n) -> arrays of the same kinds."""
    if not box.checked:  # the first step: the card counts all of it, the processor its beginning again
        share = box.start(start, box.part(n), targets, tables, kinds)
        got = card(start, n)
        share.done.wait()
        if share.error:
            raise share.error
        for mine, theirs in zip(share.outs[:3], got):  # what else a kernel writes is only filled in for a row it declined
            if mine[:share.n].tobytes() != theirs[:share.n].tobytes():
                raise RuntimeError("the processor counted a different number")
        box.checked = True
        return got
    own = box.part(n)
    share = box.start(start + n - own, own, targets, tables, kinds)
    t = time.perf_counter()
    got = card(start, n - own) if n > own else [np.empty(0, dtype=k) for k in kinds]
    spent = time.perf_counter() - t
    share.done.wait()
    if share.error:
        raise share.error
    box.learn(n - own, spent, share)
    return [np.concatenate([a, b[:own]]) for a, b in zip(got, share.outs)]
