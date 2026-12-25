"""The processor's share of the scan (farm.hybrid.cpu) and the launches by policy: the same bits as one device in one launch."""

import importlib.util
import os
import tempfile
import unittest
from unittest import mock

import numpy as np


def engine(hero: str, spec: str):
    from farm.catalog import load
    from farm.hybrid.mage_cl import make_engine
    from farm.runner import source_map

    space, items = load(hero, spec, "mixed", None, 30)
    return make_engine(hero, space, items, source_map(items), 5, spec)


def same(a, b) -> bool:
    return all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(a, b))


class PolicyTest(unittest.TestCase):
    def test_launch_by_launch_is_the_whole_fight(self) -> None:
        for hero, spec in (("monk", "brewmaster"), ("witch_doctor", "voodoo"), ("warlock", "destruction"), ("dragon_sentinel", "emerald")):
            e, n = engine(hero, spec), 700
            zero = np.zeros(n, dtype=np.uint32)
            whole = e.rows(np.arange(5000, 5000 + n), zero, zero, np.zeros((n, 11), dtype=np.int32))  # every policy in one launch
            self.assertTrue(same(e.bare(5000, n), whole), hero)
            self.assertEqual(e.launches, e.POLICIES[spec])


class RoomTest(unittest.TestCase):
    """A fight that overflows the kernel's arrays is counted by the same kernel with more room (class_cl.with_room)."""

    def test_a_tight_kernel_gives_the_same_numbers(self) -> None:
        import re

        from farm.catalog import load
        from farm.hybrid.berserker_cl import BerserkerCL
        from farm.runner import source_map

        class Tight(BerserkerCL):
            KERNEL = re.sub(r"#define NCH \d+", "#define NCH 16", BerserkerCL.KERNEL)

        worn = ["Darkflayer", "Mok'Nathal Vestment", "Maelstrom's Fury", "Mechanical Mace", "Elemental Orb (Frost)", "Venombite"]
        space, items = load("berserker", "headhunter", "mixed", None, 150)
        code = {i.name: c for c, i in items.items()}
        build = [code[n] for n in worn]
        roomy, tight = (kind(space, items, source_map(items), 5, None, "headhunter") for kind in (BerserkerCL, Tight))
        args = ([roomy.picks_of(build)] * 3, [0] * 3, [0] * 3, [[0] * 11] * 3)
        want, got = roomy.pick(*args), tight.pick(*args)
        self.assertFalse(want[2].any())
        self.assertTrue(same(want, got))
        self.assertEqual(tight.counts["wide_rows"], 3)
        self.assertEqual(tight.report(build), roomy.report(build))


@unittest.skipUnless(importlib.util.find_spec("ziglang"), "no ziglang")
class CpuTest(unittest.TestCase):
    def test_same_bits_as_the_card(self) -> None:
        from farm.hybrid import cpu

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, FARM_CPU="1", FARM_DATA=tmp):
            for hero, spec in (("monk", "windwalker"), ("priest", "shadow"), ("berserker", "fury"), ("mage", "fire")):
                e = engine(hero, spec)
                want = [e.bare(at, 4096) for at in (0, 40000, 90000)]
                e.cpu = cpu.helper(e, "priest_bare" if hero == "priest" else "cls_bare")
                self.assertIsNotNone(e.cpu, hero)
                for at, w in zip((0, 40000, 90000), want):
                    self.assertTrue(same(e.bare(at, 4096), w), hero)
                self.assertIsNotNone(e.cpu, hero)
                self.assertGreater(e.cpu.sets, 0, hero)

    def test_a_failure_leaves_the_card(self) -> None:
        from farm.hybrid import cpu

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, FARM_CPU="1", FARM_DATA=tmp):
            e = engine("rogue", "combat")
            want = e.bare(0, 4096)
            e.cpu = cpu.helper(e)
            with mock.patch.object(e.cpu, "run", side_effect=OSError("blocked")):
                self.assertTrue(same(e.bare(0, 4096), want))
            self.assertIsNone(e.cpu)
            with mock.patch.object(cpu, "library", side_effect=RuntimeError("no compiler")):
                self.assertIsNone(cpu.helper(e))
        with mock.patch.dict(os.environ, FARM_CPU=""):
            self.assertIsNone(cpu.helper(e))


if __name__ == "__main__":
    unittest.main()
