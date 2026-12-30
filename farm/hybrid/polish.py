"""The last stage of a run (user decision 2026-12-24): the finished lists are improved by a local search.

The scan admits item sextuples by their bare DPS out of the top-N items of the one-slot table, so builds whose items only
pay together (Sanguine Gaze, Tiger's Visage, ...) and talents without a gain of their own never reach it. Here the best
builds of every list are climbed over ALL items of the class, all its talents, the glyph pool and the 30 points: single
swaps, pairs of items, talents (one and two at a time), every glyph triple, points (greedy, then moved between the stats).

The scan's builds are not the only starts (user decision 2026-12-25, together with the smaller top): around EVERY item of
the class a build is put together one item at a time, all of them get talents, glyphs and points, and the best are climbed
as well. So an item outside the top has its say, however weak it is alone. The neighbours of the best four builds then go
through the full refinement and fill the list, and their talents and glyphs are changed one by one with the points dealt
anew. A list never gets worse: the scan's rows stay in the ranking.

Rows found here carry a negative ``chunk`` (they have no number in the run's space) and ``"polished": true``.
"""

from __future__ import annotations

import importlib
import itertools
import json
import threading
import time

import numpy as np

from farm import limits
from farm.hybrid import together

SEEDS = {"top": 8, "top_shop_random": 4, "top_shop": 4, "top_random": 4}
STARTS = {"top": 64, "top_shop_random": 32, "top_shop": 32, "top_random": 32}  # climbs from the builds around every item
ALLOWED = {"top": None, "top_shop_random": "shop_random", "top_shop": "shop", "top_random": "drop"}
POOL_LISTS = {"mixed": tuple(ALLOWED), "shop": ("top", "top_shop"), "drop": ("top", "top_random")}
POOL_SOURCES = {"mixed": {"shop", "drop", "legendary"}, "shop": {"shop", "legendary"}, "drop": {"drop", "legendary"}}
PAIR_ITEMS = 32      # items of the pair swaps: the best single swaps
NEIGHBOURS = 48      # sextuples around a finisher that get the full refinement
FINISHERS = 4        # the best climbs of a list, whose neighbours are tried as well
LEADERS = 4          # builds whose talents, glyphs and points every listed sextuple tries in the end
ROWS = 1024          # rows of one launch at first; grows while a launch stays under LAUNCH_S (Windows watchdog)
LAUNCH_S = 0.4
MOVES = (1, 2, 3, 5, 8, 12)  # points taken from one stat to another at once
EPS = 1.0 + 1e-9


class Stopped(Exception):
    pass


class Climber:
    """Builds are (items, talents, glyphs, points): sorted piece indices, code tuples, a points tuple in ESC_ATTRS order."""

    def __init__(self, engine, talents, glyphs, stop=lambda: False, slots=(3, 4, 3)):
        from sunken_sim.esc import ESC_ATTRS, ESC_CAP, esc_open, esc_total

        self.e, self.T, self.G, self.stop = engine, tuple(talents), tuple(glyphs), stop
        self.pieces = engine.space.pieces
        self.kind = ["amp" if p.amp else p.kind for p in self.pieces]
        self.zero = (0,) * len(ESC_ATTRS)
        self.cap, self.points, self.fights, self.launches, self.rows = ESC_CAP, esc_total(), 0, 0, ROWS
        self.open = [i for i, a in enumerate(ESC_ATTRS) if a in esc_open()]  # the stats the run puts points into
        self.slots = slots  # talents without / with an item that adds a slot, glyphs: they follow the hero's level
        self.gcombos = list(itertools.combinations(self.G, min(slots[2], len(self.G))))
        self.tm = {c: engine.talent_mask([c]) for c in self.T}
        self.gm = {c: engine.glyph_mask([c]) for c in self.G}

    # ---- fights
    def values(self, builds) -> np.ndarray:
        share = together.ask()  # climbs that go side by side share the launches (farm.hybrid.together)
        return share(builds) if share else self.launch(builds)

    def side_by_side(self, jobs: list) -> list:
        """The results of the callables; their fights share the launches, also with the searches around this one. The first
        exception is raised."""

        def answer(requests: list) -> list:
            d = self.values([b for r in requests for b in r])
            at, out = 0, []
            for r in requests:
                out.append(d[at:at + len(r)])
                at += len(r)
            return out

        got = together.run_together(jobs, answer)
        for _value, error in got:
            if error is not None:
                raise error
        return [value for value, _error in got]

    def launch(self, builds) -> np.ndarray:
        out = []
        at = 0
        while at < len(builds):
            if self.stop():
                raise Stopped
            part = builds[at:at + self.rows]
            t0, slept = time.perf_counter(), limits.slept
            tm = [sum(self.tm[c] for c in b[1]) for b in part]
            gm = [sum(self.gm[c] for c in b[2]) for b in part]
            dps, _group, status = self.e.pick([list(b[0]) for b in part], tm, gm, [list(b[3]) for b in part])
            out.append(np.where((np.asarray(status) == 0) & np.isfinite(dps), dps, -1.0))
            spent = time.perf_counter() - t0 - (limits.slept - slept)  # the card's rests are not its work
            at += len(part)
            self.launches += 1
            if len(part) == self.rows:
                self.rows = int(max(256, min(1 << 16, 2 * self.rows, self.rows * LAUNCH_S / max(spent, 1e-6))))
        self.fights += len(builds)
        return np.concatenate(out) if out else np.empty(0)

    def best(self, builds, now, floor):
        """The best of the builds if it beats the floor, else now."""
        if not builds:
            return now, floor
        d = self.values(builds)
        j = int(d.argmax())
        return (builds[j], float(d[j])) if d[j] > floor * EPS else (now, floor)

    # ---- rules of a sextuple (farm.space)
    def legal(self, items) -> bool:
        kinds = [self.kind[i] for i in items]
        return kinds.count("leg") <= 1 and kinds.count("orb") <= 1 \
            and all(self.kind[i] == "stack" or items.count(i) == 1 for i in set(items))

    def amp(self, items) -> bool:
        return any(self.kind[i] == "amp" for i in items)

    def picks(self, items) -> int:
        return min(self.slots[1] if self.amp(items) else self.slots[0], len(self.T))

    def dressed(self, items, t):
        """The talent sets a sextuple can take over from t: as they are, one less, or one more."""
        n = self.picks(items)
        if len(t) == n:
            return [t]
        if len(t) > n:
            return [c for c in itertools.combinations(t, n)]
        return [tuple(sorted(t + (x,))) for x in self.T if x not in t] if n == len(t) + 1 else []

    def swaps(self, build, pool, ok):
        items, t, g, p = build
        seen, out = {items}, []
        for k in range(6):
            for i in pool:
                new = tuple(sorted(items[:k] + (i,) + items[k + 1:]))
                if new in seen or not self.legal(new) or not ok(new):
                    continue
                seen.add(new)
                out += [(new, x, g, p) for x in self.dressed(new, t)]
        return out

    # ---- one coordinate at a time
    def step_items(self, build, value, pool, ok):
        while True:
            cand = self.swaps(build, pool, ok)
            new, v = self.best(cand, build, value)
            if new is build:
                return build, value
            build, value = new, v

    def step_pairs(self, build, value, pool, ok):
        """Two items at once, from the items whose single swap costs least."""
        cand = self.swaps(build, pool, ok)
        if not cand:
            return build, value
        d = self.values(cand)
        have, near = set(build[0]), []
        for j in np.argsort(-d, kind="stable"):
            for i in cand[j][0]:
                if i not in have:
                    have.add(i)
                    near.append(i)
            if len(near) >= PAIR_ITEMS:
                break
        items, t, g, p = build
        seen, out = {items}, []
        for a, b in itertools.combinations(range(6), 2):
            rest = tuple(items[k] for k in range(6) if k not in (a, b))
            for x, y in itertools.combinations_with_replacement(near, 2):
                new = tuple(sorted(rest + (x, y)))
                if new in seen or not self.legal(new) or not ok(new):
                    continue
                seen.add(new)
                if self.picks(new) == len(t):
                    out.append((new, t, g, p))
        return self.best(out, build, value)

    def step_talents(self, build, value):
        items, t, g, p = build
        n = self.picks(items)
        while len(t) < n:  # greedy fill (n is never above the number of talents)
            cand = [(items, tuple(sorted(t + (x,))), g, p) for x in self.T if x not in t]
            d = self.values(cand)
            build = cand[int(d.argmax())]
            t, value = build[1], float(d.max())
        while True:
            t = build[1]
            free = [x for x in self.T if x not in t]
            cand = [(items, tuple(sorted(keep + add)), g, p)
                    for r in (1, 2) if r <= n and r <= len(free)
                    for keep in itertools.combinations(t, n - r) for add in itertools.combinations(free, r)]
            new, v = self.best(cand, build, value)
            if new is build:
                return build, value
            build, value = new, v

    def step_glyphs(self, build, value):
        return self.best([(build[0], build[1], c, build[3]) for c in self.gcombos], build, value)

    def step_points(self, build, value):
        items, t, g, p = build
        n = len(p)
        q = list(self.zero)
        for _ in range(self.points):  # greedy from nothing, as in the run
            cand = [(items, t, g, tuple(q[:k] + [q[k] + 1] + q[k + 1:])) for k in self.open if q[k] < self.cap]
            if not cand:
                break
            q = list(cand[int(self.values(cand).argmax())][3])
        build, value = self.best([(items, t, g, tuple(q))], build, value)
        while True:  # then points from one stat to another, several at once too: many stats pay in steps
            p = build[3]
            cand = []
            for a in range(n):
                for b in self.open:
                    for k in MOVES:
                        if a != b and p[a] >= k and p[b] + k <= self.cap:
                            x = list(p)
                            x[a] -= k
                            x[b] += k
                            cand.append((items, t, g, tuple(x)))
            new, v = self.best(cand, build, value)
            if new is build:
                return build, value
            build, value = new, v

    def refine(self, build, value=None):
        """Talents, glyphs and points of one sextuple until none of them moves."""
        value = float(self.values([build])[0]) if value is None else value
        while True:
            old = value
            build, value = self.step_talents(build, value)
            build, value = self.step_glyphs(build, value)
            build, value = self.step_points(build, value)
            if value <= old * EPS:
                return build, value

    def climb(self, build, pool, ok, passed=None):
        """``passed``: the builds other climbs of the same list went through (True: one ended there); whoever comes to one
        of them stops there."""
        value = float(self.values([build])[0])
        while True:
            old = value
            build, value = self.step_items(build, value, pool, ok)
            build, value = self.refine(build, value)
            if value <= old * EPS:
                build, value = self.step_pairs(build, value, pool, ok)
                if value <= old * EPS:
                    if passed is not None:
                        passed[build] = True
                    return build, value
            if passed is not None:
                if build in passed:
                    return build, value
                passed[build] = False

    def around_items(self, pool, ok, forced=()):
        """One build around every item of the pool: five times the item that adds the most, by bare DPS."""
        forced = tuple(sorted(forced))
        grown = {i: forced if i in forced else forced + (i,) for i in pool}
        grown = {i: b for i, b in grown.items() if len(b) <= 6 and self.legal(b)}
        size = min((len(b) for b in grown.values()), default=6)
        while size < 6:
            own, cand = [], []
            for i, b in grown.items():
                if len(b) > size:
                    continue
                for x in pool:
                    new = tuple(sorted(b + (x,)))
                    if self.legal(new) and (size < 5 or ok(new)):
                        own.append(i)
                        cand.append((new + (-1,) * (5 - size), (), (), self.zero))
            best: dict = {}
            for i, b, v in zip(own, cand, self.values(cand)):
                if v > best.get(i, (0.0, None))[0]:
                    best[i] = (float(v), b[0][:size + 1])
            grown = {i: best[i][1] if i in best else b for i, b in grown.items() if i in best or len(b) > size}
            size += 1
        plain = tuple(sorted(self.G[:min(self.slots[2], len(self.G))]))
        return [(b, tuple(sorted(self.T[:self.picks(b)])), plain, self.zero) for b in dict.fromkeys(grown.values()) if ok(b)]

    def shake(self, build, value):
        """One talent or one glyph changed, whatever it costs at first, and the points dealt anew."""
        items, t, g, p = build
        tries = [(items, tuple(sorted(set(t) - {a} | {b})), g, p) for a in t for b in self.T if b not in t]
        tries += [(items, t, tuple(sorted(set(g) - {a} | {b})), p) for a in g for b in self.G if b not in g]

        def one(b):
            return self.refine(*self.step_points(b, float(self.values([b])[0])))

        return max([(build, value), *self.side_by_side([lambda b=b: one(b) for b in tries])], key=lambda x: x[1])

    def search(self, starts, pool, ok, forced=(), climbs=0, found=None, say=lambda _t: None):
        """The best build of a list from the given starts and from the builds around every item. ``found`` collects the best
        (value, build) of every sextuple."""
        found = {} if found is None else found

        def keep(build, value):
            if value > found.get(build[0], (0.0, None))[0]:
                found[build[0]] = (value, build)

        best, passed, ends = (0.0, None), {}, {}

        def end(build, value):
            nonlocal best
            keep(build, value)
            if passed[build]:
                ends[build[0]] = max(ends.get(build[0], (0.0, None)), (value, build), key=lambda x: x[0])
            best = max(best, (value, build), key=lambda x: x[0])

        for build, value in self.side_by_side([lambda b=b: self.climb(b, pool, ok, passed) for b in starts]):
            end(build, value)
        if starts:
            say(f"{len(starts)} starts of the scan -> {best[0]:.0f}")
        if climbs:
            around = self.around_items(pool, ok, forced)
            around = self.side_by_side([lambda b=b: self.refine(b) for b in around])
            around.sort(key=lambda x: -x[1])
            for build, value in around:
                keep(build, value)
            before = best[0]
            for build, value in self.side_by_side([lambda b=b: self.climb(b, pool, ok, passed) for b, _v in around[:climbs]]):
                end(build, value)
            say(f"{len(around)} builds around every item, {before:.0f} -> {best[0]:.0f}")
        # the best builds go on, each on its own way: the second best often ends above the best
        ends = sorted(((v, b) for v, b in ends.values()), key=lambda x: (-x[0], x[1]))[:FINISHERS]
        known = frozenset(found)
        for own in self.side_by_side([lambda v=v, b=b: self.finish(b, v, pool, ok, known) for v, b in ends]):
            for value, build in own.values():
                keep(build, value)
        before = best[0]
        best = max([best, *found.values()], key=lambda x: x[0])
        if best[1] is not None:
            say(f"neighbours of the best {len(ends)}, {before:.0f} -> {best[0]:.0f}")
        return best

    def finish(self, build, value, pool, ok, known=frozenset()):
        """The neighbours of a build and its talents and glyphs one by one, until nothing beats it."""
        own = {build[0]: (value, build)}
        while True:
            before = value
            near = [b for b in self.around(build, pool, ok, NEIGHBOURS) if b[0][0] not in known and b[0][0] not in own]
            for b, v in [*self.side_by_side([lambda b=b: self.refine(*b) for b in near]), self.shake(build, value)]:
                own[b[0]] = max(own.get(b[0], (0.0, None)), (v, b), key=lambda x: x[0])
            value, build = max(own.values(), key=lambda x: x[0])
            if value <= before * EPS:
                return own
            build, value = self.climb(build, pool, ok)
            own[build[0]] = max(own.get(build[0], (0.0, None)), (value, build), key=lambda x: x[0])

    def around(self, build, pool, ok, count):
        """The best sextuples one swap away (with the same talents, glyphs and points)."""
        cand = self.swaps(build, pool, ok)
        d = self.values(cand)
        out, seen = [], set()
        for j in np.argsort(-d, kind="stable"):
            if cand[j][0] in seen or d[j] <= 0:
                continue
            seen.add(cand[j][0])
            out.append((cand[j], float(d[j])))
            if len(out) >= count:
                break
        return out


def spread(rows: list[dict], count: int) -> list[dict]:
    """The best row, then those that share the fewest items with the ones already taken."""
    left, out = list(rows), []
    while left and len(out) < count:
        if not out:
            pick = 0
        else:
            took = [set(i["code"] for i in r["items"]) for r in out]
            cost = [max(len(set(i["code"] for i in r["items"]) & t) for t in took) for r in left]
            pick = int(np.argmin(cost))
        out.append(left.pop(pick))
    return out


def talents_of(hero: str, module) -> list[str]:
    from farm.top import TALENT_EXCLUDE

    skip = {"I0MD", "I0MC"} | set(TALENT_EXCLUDE.get(hero, ()))  # the page buttons of the talent book, Runemastery
    return sorted(c for c in module.TALENT_NAMES if c not in skip)


def polish(job: dict, payload: dict, space, items: dict, box: dict | None = None, say=print, device=None) -> dict:
    """The payload of a finished run (farm.runner._write_result) with its lists improved. A stop request returns the
    lists reached so far."""
    from farm.admission import final_keep, policy
    from farm.catalog import own_parts, with_pieces
    from farm.hybrid.class_cl import full_space
    from farm.hybrid.cpu import helper
    from farm.hybrid.mage_cl import make_engine
    from farm.protocol import HERO_NAME
    from farm.runner import build_group, source_map
    from sunken_sim.esc import ESC_ATTRS

    hero, spec, targets = job["hero"], job["spec"], int(job["targets"])
    module = importlib.import_module(f"farm.hybrid.{hero}_cl")
    full, all_items = full_space(hero, HERO_NAME[hero].replace(" ", ""), module.TALENT_NAMES)
    # the pool can hold items of no class list (Mind Amplifier, a preset's own items)
    full, items = with_pieces(full, all_items, [p.code for p in space.pieces])
    sources = source_map(items)
    engine = make_engine(hero, full, items, sources, targets, spec, device)
    engine.cpu = helper(engine, "priest_bare" if hero == "priest" else "cls_bare", scan=False)
    own = own_parts(job.get("preset"))
    ban = set(own.get("ban", ())) | set(own.get("drop", ()))
    c = Climber(engine, [t for t in talents_of(hero, module) if t not in ban], space.glyphs, stop=lambda: bool((box or {}).get("stop")),
                slots=(space.picks_without, space.picks_with, space.glyph_picks))
    index = {p.code: i for i, p in enumerate(full.pieces)}
    src = [sources.get(p.code, "drop") for p in full.pieces]
    pool_sources = POOL_SOURCES[job.get("pool", "mixed")]
    everything = [i for i in range(len(full.pieces)) if src[i] in pool_sources and full.pieces[i].code not in ban]
    tcode = {name: code for code, name in module.TALENT_NAMES.items()}
    tcode.update({name: code for code, name in space.talent_names.items()})
    gcode = {name: code for code, name in space.glyph_names.items()}
    keep = final_keep(policy(job))
    forced = {index[code] for code in getattr(space, "forced", ())}
    out = dict(payload)
    t0, gain, stopped = time.time(), {}, False
    serial = 0

    def of_row(row):
        return (tuple(sorted(index[i["code"]] for i in row["items"])), tuple(sorted(tcode.get(t, t) for t in row["talents"])),
                tuple(sorted(gcode.get(g, g) for g in row["glyphs"])), tuple(int(row["points"].get(a, 0)) for a in ESC_ATTRS))

    def to_row(build, value, item_dps):
        nonlocal serial
        serial -= 1
        b, t, g, p = build
        return {"dps": value, "item_dps": item_dps, "fights": 0, "chunk": serial,
                "group": build_group([src[i] for i in b]),
                "items": [{"name": full.pieces[i].name, "code": full.pieces[i].code, "source": src[i]} for i in b],
                "talents": sorted(space.talent_names.get(x, module.TALENT_NAMES.get(x, x)) for x in t),
                "glyphs": sorted(space.glyph_names.get(x, x) for x in g),
                "points": {a: int(v) for a, v in zip(ESC_ATTRS, p)}, "polished": True}

    found: dict = {}
    talk = threading.Lock()

    def merge():
        for own in reached:
            for items, x in own.items():
                found[items] = max(found.get(items, (0.0, None)), x, key=lambda y: y[0])

    reached, searches = [], []
    for name in POOL_LISTS[job.get("pool", "mixed")]:
        rows = payload.get(name) or []
        if not rows:
            continue
        group = ALLOWED[name]
        want = POOL_SOURCES["shop"] if group == "shop" else POOL_SOURCES["drop"] if group == "drop" else pool_sources
        pool = [i for i in everything if src[i] in want]
        seeds, own = spread(rows, SEEDS[name]), {}
        reached.append(own)

        def ok(b, group=group):
            return forced <= set(b) and (group is None or build_group([src[i] for i in b]) == group)

        def tell(text, name=name):
            with talk:
                say(f"polishing {name}: {text}, fights {c.fights:,}")

        def one_list(name=name, seeds=seeds, own=own, pool=pool, ok=ok, tell=tell):
            for row, value in zip(seeds, c.values([of_row(row) for row in seeds])):
                if abs(value - row["dps"]) > 1e-6 * abs(row["dps"]):
                    raise RuntimeError(f"{name}: row {row['dps']} came out as {value}")
            c.search([of_row(row) for row in seeds], pool, ok, forced, STARTS[name], own, tell)

        searches.append(one_list)
    try:
        c.side_by_side(searches)  # the lists go side by side too
        merge()
        # one sextuple can stop at different talents, glyphs and points: the listed ones also try those of the leaders
        for _ in range(2):
            ranked = sorted(found.values(), key=lambda x: -x[0])
            listed = {}
            for group in {ALLOWED[name] for name in POOL_LISTS[job.get("pool", "mixed")]}:
                rows = [x for x in ranked if group is None or build_group([src[i] for i in x[1][0]]) == group]
                listed.update((x[1][0], x) for x in rows[:keep])
            styles = list(dict.fromkeys(b[1:] for _v, b in ranked[:LEADERS]))
            tries = [(items, talents, g, p) for items in listed for t, g, p in styles for talents in c.dressed(items, t)[:1]
                     if (talents, g, p) != listed[items][1][1:]]
            better = False
            for build, value in c.side_by_side([lambda b=b: c.refine(b) for b in tries]):
                if value > found[build[0]][0] * EPS:
                    found[build[0]] = (value, build)
                    better = True
            if not better:
                break
    except Stopped:
        stopped = True
        merge()
    c.stop = lambda: False  # the bare DPS of the finished builds still needs fights
    bare = c.values([(b[0], (), (), c.zero) for _v, b in found.values()])
    new = [to_row(b, v, float(d)) for (v, b), d in zip(found.values(), bare)]
    for name in ALLOWED:
        old = payload.get(name) or []
        group = ALLOWED[name]
        merged = {}
        for row in list(old) + [r for r in new if group is None or r["group"] == group]:
            key = tuple(sorted(i["code"] for i in row["items"]))
            if key not in merged or row["dps"] > merged[key]["dps"]:
                merged[key] = row
        ranked = sorted(merged.values(), key=lambda r: (-r["dps"], r["chunk"]))[:keep]
        out[name] = [dict(r, place=k) for k, r in enumerate(ranked, start=1)]
        if ranked:
            gain[name] = {"before": old[0]["dps"] if old else None, "after": ranked[0]["dps"]}
    out["polish"] = {"fights": c.fights, "launches": c.launches, "seconds": round(time.time() - t0, 1), "stopped": stopped, "lists": gain,
                     "items": len(full.pieces), "talents": len(c.T), "glyphs": len(c.G)}
    return out


def polish_file(path: str, job: dict, space, items: dict, box=None, say=print) -> dict:
    """Rewrite a finished result file with the improved lists."""
    from pathlib import Path

    from farm.paths import atomic_write

    data = polish(job, json.loads(Path(path).read_text(encoding="utf-8")), space, items, box, say)
    atomic_write(Path(path), json.dumps(data, ensure_ascii=False, indent=2))
    return data["polish"]
