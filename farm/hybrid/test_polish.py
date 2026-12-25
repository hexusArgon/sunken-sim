"""The polishing stage: rules of a sextuple, no list gets worse, sources of the lists, forced items, stop."""
import itertools
import unittest

import numpy as np

from farm.hybrid.polish import Climber, polish
from farm.space import Piece, Space


class Fake:
    """An engine whose damage is a sum of item values with a pair that only pays together."""

    def __init__(self, space):
        self.space = space
        self.n = len(space.pieces)

    def talent_mask(self, codes):
        return sum(1 << self.space.talents.index(c) for c in codes)

    def glyph_mask(self, codes):
        return sum(1 << self.space.glyphs.index(c) for c in codes)

    def pick(self, picks, tm, gm, points):
        out = []
        for b, t, g, p in zip(picks, tm, gm, points):
            v = 100.0 + sum(b) + 3 * t + g + 0.5 * p[3] - 0.01 * p[3] ** 2 + 0.2 * p[5]
            if {0, 1} <= set(b):
                v += 500
            out.append(v)
        return np.array(out), np.zeros(len(out), np.uint8), np.zeros(len(out), np.uint8)


def space():
    kinds = ["one"] * 8 + ["stack", "leg", "leg", "orb", "orb"]
    pieces = [Piece(f"I{i:03d}", k, amp=False, name=f"n{i}") for i, k in enumerate(kinds)]
    pieces.append(Piece("I013", "one", amp=True, name="amp"))
    return Space(pieces, ["T0", "T1", "T2", "T3", "T4"], ["G0", "G1", "G2", "G3"], picks_without=3, picks_with=4)


class ClimberTest(unittest.TestCase):
    def setUp(self):
        self.s = space()
        self.c = Climber(Fake(self.s), self.s.talents, self.s.glyphs)

    def test_rules(self):
        self.assertFalse(self.c.legal((0, 1, 2, 3, 9, 10)))
        self.assertFalse(self.c.legal((0, 1, 2, 3, 11, 12)))
        self.assertFalse(self.c.legal((0, 0, 1, 2, 3, 4)))
        self.assertTrue(self.c.legal((0, 1, 2, 8, 8, 8)))

    def test_climb_finds_the_pair_and_the_talent_slot(self):
        start = ((2, 3, 4, 5, 6, 7), ("T0", "T1", "T2"), ("G0", "G1", "G2"), self.c.zero)
        build, value = self.c.climb(start, range(len(self.s.pieces)), lambda b: True)
        self.assertTrue({0, 1} <= set(build[0]))
        self.assertIn(13, build[0])
        self.assertEqual(build[1], ("T1", "T2", "T3", "T4"))
        self.assertEqual(build[2], ("G1", "G2", "G3"))
        self.assertEqual(sum(build[3]), 30)
        self.assertTrue(self.c.legal(build[0]))
        self.assertAlmostEqual(value, float(self.c.values([build])[0]))
        best = max(sum(b) + 500 * ({0, 1} <= set(b)) for b in itertools.combinations_with_replacement(range(14), 6)
                   if self.c.legal(b) and 13 in b)
        self.assertEqual(sum(build[0]) + 500, best)

    def test_builds_around_every_item(self):
        pool = range(len(self.s.pieces))
        got = [b[0] for b in self.c.around_items(pool, lambda b: True)]
        self.assertTrue(all(len(b) == 6 and self.c.legal(b) for b in got))
        self.assertEqual({i for b in got for i in b}, set(pool))  # every item has a build with it
        self.assertEqual(len(got), len(set(got)))
        around = self.c.around_items(pool, lambda b: 2 in b and 3 in b, forced=(2, 3))
        self.assertTrue(around and all({2, 3} <= set(b[0]) for b in around))
        self.assertEqual(self.c.around_items(pool, lambda b: False), [])

    def test_search_needs_no_start_from_the_scan(self):
        found = {}
        value, build = self.c.search([], range(len(self.s.pieces)), lambda b: True, climbs=4, found=found)
        self.assertTrue({0, 1, 13} <= set(build[0]))
        self.assertAlmostEqual(value, float(self.c.values([build])[0]))
        self.assertEqual(value, max(v for v, _b in found.values()))

    def test_climbs_that_meet_go_on_once(self):
        """A climb stops at a build that another one went through, never at its own."""
        start = ((2, 3, 4, 5, 6, 7), ("T0", "T1", "T2"), ("G0", "G1", "G2"), self.c.zero)
        everything, ok = range(len(self.s.pieces)), lambda b: True
        alone, passed = self.c.climb(start, everything, ok), {}
        self.assertEqual(self.c.climb(start, everything, ok, passed), alone)
        self.assertTrue(passed[alone[0]])
        n = self.c.fights
        self.c.climb(start, everything, ok, passed)
        first = self.c.fights - n
        self.c.climb(start, everything, ok)
        self.assertLess(first, self.c.fights - n - first)

    def test_points_move_in_blocks(self):
        class Steps(Fake):
            def pick(self, picks, tm, gm, points):
                # the seventh stat pays in steps of five points, more than the fourth, which pays at once
                v = [100.0 + p[3] + 10.0 * (p[6] // 5) for p in points]
                return np.array(v), np.zeros(len(v), np.uint8), np.zeros(len(v), np.uint8)

        c = Climber(Steps(self.s), self.s.talents, self.s.glyphs)
        build = ((2, 3, 4, 5, 6, 7), ("T0", "T1", "T2"), ("G0", "G1", "G2"), c.zero)
        build, value = c.step_points(build, 100.0)
        self.assertEqual((build[3][3], build[3][6], value), (10, 20, 150.0))

    def test_shake_leaves_a_talent_that_pays_only_with_other_points(self):
        class Tied(Fake):
            def pick(self, picks, tm, gm, points):
                # T4 is the best talent, but only with points in the seventh stat, which pays nothing without it
                v = [100.0 + 5 * bool(t & 1) + 4 * bool(t & 2) + 3 * bool(t & 4) + 2 * bool(t & 8)
                     + (p[6] * 3.0 if t & 16 else 0.0) + p[3] for t, p in zip(tm, points)]
                return np.array(v), np.zeros(len(v), np.uint8), np.zeros(len(v), np.uint8)

        c = Climber(Tied(self.s), self.s.talents, self.s.glyphs)
        points = tuple(20 if k == 3 else 0 for k in range(len(c.zero)))
        build, value = c.refine(((2, 3, 4, 5, 6, 7), ("T0", "T1", "T2"), ("G0", "G1", "G2"), points))
        self.assertNotIn("T4", build[1])
        build, more = c.shake(build, value)
        self.assertIn("T4", build[1])
        self.assertGreater(more, value)


class PolishTest(unittest.TestCase):
    """On the real kernel (needs an OpenCL float64 device)."""

    @classmethod
    def setUpClass(cls):
        from farm.catalog import load
        from farm.hybrid import polish as P
        from farm.hybrid.mage_cl import make_engine
        from farm.runner import build_group, source_map

        cls.P, cls.keep = P, (dict(P.SEEDS), P.NEIGHBOURS, dict(P.STARTS), P.FINISHERS)
        P.SEEDS = {k: 1 for k in P.SEEDS}
        P.NEIGHBOURS = 3
        P.FINISHERS = 1
        P.STARTS = {**{k: 0 for k in P.STARTS}, "top_shop": 1}
        cls.space, cls.items = load("warrior", "fury", "mixed", None, 9)
        try:
            e = make_engine("warrior", cls.space, cls.items, source_map(cls.items), 5, "fury")
        except Exception as exc:
            raise unittest.SkipTest(str(exc))
        src = source_map(cls.items)
        cls.job = dict(hero="warrior", spec="fury", pool="mixed", targets=5, top=9)
        cls.payload = {k: [] for k in P.ALLOWED}
        for chunk in range(0, cls.space.total, 97):
            codes = cls.space.decode(chunk)[0]
            group = build_group([src[c] for c in codes])
            name = {"shop_random": "top_shop_random", "shop": "top_shop", "drop": "top_random"}.get(group)
            if len(cls.payload["top"]) >= 6 and (name is None or cls.payload[name]):
                continue
            a = (cls.space.talents, cls.space.glyphs, cls.space.picks_without, cls.space.picks_with, cls.space.glyph_picks)
            dps, tal, gly, points, _n = e.refine(chunk, tuple(cls.items[c] for c in codes), *a)
            row = {"dps": dps, "chunk": chunk, "group": group, "points": dict(points),
                   "items": [{"name": cls.items[c].name, "code": c, "source": src[c]} for c in codes],
                   "talents": [cls.space.talent_names[t] for t in tal], "glyphs": [cls.space.glyph_names[g] for g in gly]}
            for k in ("top", name):
                if k and len(cls.payload[k]) < 6:
                    cls.payload[k].append(row)
        for k in cls.payload:
            cls.payload[k].sort(key=lambda r: -r["dps"])
        cls.out = polish(cls.job, cls.payload, cls.space, cls.items, say=lambda _t: None)

    @classmethod
    def tearDownClass(cls):
        cls.P.SEEDS, cls.P.NEIGHBOURS, cls.P.STARTS, cls.P.FINISHERS = cls.keep

    def test_better_and_ranked(self):
        for name in self.P.ALLOWED:
            old, new = self.payload[name], self.out[name]
            self.assertGreaterEqual(len(new), len(old))
            self.assertEqual([r["dps"] for r in new], sorted((r["dps"] for r in new), reverse=True))
            if old:
                self.assertGreaterEqual(new[0]["dps"], old[0]["dps"])
            self.assertEqual(len({r["chunk"] for r in new}), len(new))
        self.assertGreater(self.out["top"][0]["dps"], self.payload["top"][0]["dps"])

    def test_sources(self):
        for name, group in self.P.ALLOWED.items():
            for row in self.out[name]:
                if group:
                    self.assertEqual(row["group"], group)

    def test_result_space_holds_the_rows(self):
        from farm.catalog import for_result
        from farm.hybrid.mage_cl import make_engine
        from farm.runner import source_map
        from sunken_sim.esc import ESC_ATTRS

        sp, items = for_result("warrior", self.space, self.items, self.out)
        e = make_engine("warrior", sp, items, source_map(items), 5, "fury")
        tc = {n: c for c, n in sp.talent_names.items()}
        gc = {n: c for c, n in sp.glyph_names.items()}
        for r in self.out["top"]:
            d, _g, st = e.pick([e.picks_of([i["code"] for i in r["items"]])], [e.talent_mask([tc[t] for t in r["talents"]])],
                               [e.glyph_mask([gc[g] for g in r["glyphs"]])], [[r["points"].get(a, 0) for a in ESC_ATTRS]])
            self.assertEqual(int(st[0]), 0)
            self.assertAlmostEqual(float(d[0]) / r["dps"], 1.0, places=9)

    def test_stop_keeps_the_scan(self):
        out = polish(self.job, self.payload, self.space, self.items, box={"stop": True}, say=lambda _t: None)
        self.assertTrue(out["polish"]["stopped"])
        self.assertEqual([r["dps"] for r in out["top"]], [r["dps"] for r in self.payload["top"]])


if __name__ == "__main__":
    unittest.main()
