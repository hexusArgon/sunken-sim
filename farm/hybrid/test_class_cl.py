"""Exact OpenCL class engines: routing and the report buffers.

Every class with an exact kernel is GPU only now (the last Python fight models, Shaman and Priest, were removed
2026-12-08); the kernels are checked against the frozen Python == GPU fights in farm/hybrid/test_fixtures.py.
    python -m unittest farm.hybrid.test_class_cl
"""
import unittest

from farm.hybrid import mage_cl

CASES = (("shaman", "restoration"), ("shaman", "enhancement"), ("shaman", "elemental"),
         ("paladin", "retribution"), ("paladin", "protection"), ("paladin", "holy"))


class ClassCLTest(unittest.TestCase):
    def test_route_lists_the_new_specs(self):
        from farm.hybrid.opencl_route import SPECS, wanted
        for case in CASES:
            self.assertIn(case, SPECS)
            self.assertIn(case, mage_cl.OPENCL_SPECS)
        self.assertTrue(wanted(dict(hero="paladin", spec="holy", backend="opencl")))
        # GPU only: the opt-out cannot apply (no Python fight model left)
        self.assertTrue(wanted(dict(hero="shaman", spec="elemental", backend="opencl", opencl=False)))
        self.assertFalse(wanted(dict(hero="feral_druid", spec="feral", backend="opencl")))


class SourceCountTest(unittest.TestCase):
    """the report buffers are sized by the kernel's NSRC: the host constant and the names must agree with it"""

    def test_nsrc_matches_kernel_and_names(self):
        import importlib
        import re

        for hero in ("berserker", "death_knight", "demon_hunter", "dragon_sentinel", "druid", "feral_druid", "hunter",
                     "monk", "mage", "necromancer", "paladin", "shaman"):
            mod = importlib.import_module(f"farm.hybrid.{hero}_cl")
            cls = [getattr(mod, k) for k in dir(mod) if k.endswith("CL") and k != "ExactCL"
                   and isinstance(getattr(mod, k), type) and hasattr(getattr(mod, k), "NSRC")][-1]
            n = int(re.search(r"#define NSRC (\d+)", mod.KERNEL).group(1))
            self.assertEqual(cls.NSRC, n, hero)
            self.assertLessEqual(n, 64, hero)  # the ulong `seen` mask of the source ledger
            names = cls.SOURCE_NAMES
            if isinstance(names, property):
                for spec in mod.SPECS:
                    obj = cls.__new__(cls)
                    obj.spec = spec
                    self.assertEqual(len(names.fget(obj)), n, (hero, spec))
            else:
                self.assertEqual(len(names), n, hero)


if __name__ == "__main__":
    unittest.main()
