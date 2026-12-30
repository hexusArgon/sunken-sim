"""The processor's share of the scan: the class's own kernel, compiled for the CPU, counts part of every step.

The kernel text is OpenCL C; a short prelude makes it plain C, and `python -m ziglang cc` (a compiler that comes as a pip
package) builds a library from it once per kernel and set of options. A step of n item sets is cut in two: the card takes the
first part, the processor's threads the rest, in proportion to their measured speeds, so both finish together. Small launches of
explicit fights (the choice of talents, glyphs and points, the polishing stage) are the processor's alone: the card needs a tenth
of a second for a launch however few fights are in it. The numbers are the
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

from farm import limits

PIECE = 32  # sets a thread takes at a time
CHECK = 512  # rows of the first launch both devices count
SMALL = 8192  # explicit fights: launches below this go to the processor whole until both speeds are known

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
        try:
            os.replace(out, path)
        except PermissionError:  # Windows: another process of the run was first and already uses its copy
            if not path.exists():
                raise
    finally:
        for p in (src, out, *folder.glob(f"{name}.{os.getpid()}.*")):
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
    """The part of one launch the threads are counting: the rows first..n."""

    def __init__(self, run, first: int, n: int, outs: list[np.ndarray], args: list, piece: int, keep) -> None:
        self.run, self.n, self.outs, self.args, self.piece, self.keep = run, n - first, outs, args, piece, keep
        self.next, self.stop, self.left = first, n, n - first
        self.began, self.seconds = time.perf_counter(), 0.0
        self.done = threading.Event()
        self.error: Exception | None = None
        if self.left <= 0:
            self.done.set()


def _c(a):
    """An argument of a kernel for ctypes."""
    if isinstance(a, np.ndarray):
        return ctypes.c_void_p(a.ctypes.data)
    return ctypes.c_longlong(int(a)) if isinstance(a, np.int64) else ctypes.c_double(float(a)) if isinstance(a, np.floating) else ctypes.c_int(int(a))


class Helper:
    """Threads that run the kernels of one engine: the scan's (bare) and those of explicit fights (rows, pick)."""

    def __init__(self, engine, kernel: str = "cls_bare", threads: int = 0) -> None:
        self.source, self.bare = engine.bare_source, kernel
        self.options = {kernel: engine.bare_options}
        self.dressed = [o for o in engine.bare_options if not o.startswith("-DTALENTS=")] + ["-DTALENTS=1"]
        self.runs: dict = {}
        self.last = []  # the scan kernel's "only", "pick" and "out_seen": every policy in one go
        if getattr(engine, "POLICIES", {}).get(engine.spec) is not None:
            self.last = [ctypes.c_int(-1)] + [ctypes.c_void_p(None)] * (2 if engine.SEEN_STEP else 0)
        # one thread stays for the card's driver and Python; several processes of a run share the rest
        shares = max(1, int(os.environ.get("FARM_WORKERS") or 1))
        self.threads = threads or max(1, -(-((os.cpu_count() or 2) - 1) // shares))
        self.allowed = self.threads  # by the user's limit (farm/limits.py), at the start of every launch
        self.card = 1.0
        self.speed: dict = {}  # (kernel, size of the launch) -> [card, processor], rows a second
        self.checked: set = set()
        self.sets = 0
        self._cond = threading.Condition()
        self._share: Share | None = None
        for k in range(self.threads):
            threading.Thread(target=self._work, args=(k,), daemon=True).start()

    def kernel(self, name: str):
        if name not in self.runs:
            from farm.paths import data_dir

            path = library(self.source, name, self.options.get(name, self.dressed), data_dir() / "cache" / "native")
            run = getattr(ctypes.CDLL(str(path)), "cpu_run")
            run.restype = None
            self.runs[name] = run
        return self.runs[name]

    # -- threads
    def _work(self, number: int) -> None:
        _calm()
        while True:
            with self._cond:
                while number >= self.allowed or self._share is None or self._share.next >= self._share.stop:
                    self._cond.wait()
                share = self._share
                lo = share.next
                hi = share.next = min(share.stop, lo + share.piece)
            try:
                share.run(ctypes.c_int(lo), ctypes.c_int(hi), *share.args)  # ctypes lets the other threads run meanwhile
            except Exception as exc:
                share.error = exc
            with self._cond:
                share.left -= hi - lo
                if share.left <= 0:
                    share.seconds = time.perf_counter() - share.began
                    share.done.set()

    def start(self, name: str, first: int, n: int, args: list, kinds: tuple) -> Share:
        """Counts the rows first..n of a launch of n in the background; args are the kernel's on the host, without outputs."""
        outs = [np.zeros(max(n, 1), dtype=k) for k in kinds]
        piece = max(1, min(PIECE, (n - first) // (4 * self.allowed)))
        share = Share(self.kernel(name), first, n, outs, [*map(_c, args), *map(_c, outs), *(self.last if name == self.bare else [])], piece, args)
        with self._cond:
            self._share = share
            self._cond.notify_all()
        return share

    def limit(self) -> None:
        """The user's limits as they are now; the speeds learned under the old ones are carried over."""
        allowed, card = limits.threads(self.threads), limits.card()
        if (allowed, card) != (self.allowed, self.card):
            for pair in self.speed.values():
                pair[0] *= card / self.card
                pair[1] *= allowed / self.allowed
            with self._cond:
                self.allowed, self.card = allowed, card

    def part(self, name: str, n: int) -> int:
        """How many of n rows the processor should take."""
        card, own = self.speed.get((name, n.bit_length()), (0.0, 0.0))
        if name != self.bare:
            # a launch of a hundred fights takes the card as long as one of thousands; the processor has them at once
            share = own / (own + card) if own and card else 1.0 if n < SMALL else 0.5
            return n if share > 0.9 else int(n * share)
        return int(n * own / (own + card)) // PIECE * PIECE if own and card else min(n // 8, 64 * self.allowed)

    def learn(self, name: str, n: int, card_rows: int, card_s: float, share: Share) -> None:
        pair = self.speed.setdefault((name, n.bit_length()), [0.0, 0.0])
        for k, rows, s, least in ((0, card_rows, card_s, 0.02), (1, share.n, share.seconds, 0.002)):
            if rows > 0 and s > least:
                pair[k] = rows / s if not pair[k] else pair[k] + 0.5 * (rows / s - pair[k])
        self.sets += max(share.n, 0)


def helper(engine, kernel: str = "cls_bare", scan: bool = True) -> Helper | None:
    """The run's helper when FARM_CPU=1 asks for one, else None. scan: the scan's kernel is built at once."""
    if os.environ.get("FARM_CPU", "") != "1":
        return None
    try:
        t = time.perf_counter()
        got = Helper(engine, kernel)
        limits.helped = True
        got.kernel(kernel if scan else kernel.rsplit("_", 1)[0] + "_pick")
        print(f"processor helps: {got.threads} threads, its kernel ready in {time.perf_counter() - t:.1f} s", flush=True)
        return got
    except Exception as exc:
        print(f"the processor does not help, the card counts alone: {type(exc).__name__}: {exc}", flush=True)
        return None


def together(box: Helper, name: str, n: int, args: list, kinds: tuple, card) -> list[np.ndarray]:
    """A launch of n rows on both devices. card(m) counts the first m -> arrays of the same kinds."""
    box.limit()
    if name not in box.checked:  # the first launch: the card counts all of it, the processor its end again
        share = box.start(name, max(0, n - CHECK), n, args, kinds)
        got = card(n)
        share.done.wait()
        if share.error:
            raise share.error
        for mine, theirs in zip(share.outs[:3], got):  # what else a kernel writes is only filled in for a row it declined
            if mine[n - share.n:n].tobytes() != theirs[n - share.n:].tobytes():
                raise RuntimeError("the processor counted a different number")
        box.checked.add(name)
        return got
    first = n - box.part(name, n)
    share = box.start(name, first, n, args, kinds)
    t = time.perf_counter()
    with limits.together():
        got = card(first) if first else [np.empty(0, dtype=k) for k in kinds]
        spent = time.perf_counter() - t + limits.owed()  # with its rest: so the processor gets more to do in the meantime
        share.done.wait()
    if share.error:
        raise share.error
    box.learn(name, n, first, spent, share)
    return [np.concatenate([a, b[first:n]]) for a, b in zip(got, share.outs)]
