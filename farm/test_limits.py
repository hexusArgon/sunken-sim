"""The load limits: how long the card rests, how many threads help, and that the numbers stay the same bits."""
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from farm import limits as L


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.file = Path(self.tmp.name) / "limits.json"
        self.env = mock.patch.dict(os.environ, FARM_LIMITS=str(self.file), FARM_LIMIT_SHARES="1", FARM_WORKERS="1")
        self.env.start()
        self.put()

    def tearDown(self) -> None:
        self.put()
        L.now()
        self.env.stop()
        L._looked, L._stamp, L._now, L._busy, L.helped = -1e9, None, dict(L.FULL), 0.0, False
        self.tmp.cleanup()

    def put(self, **some) -> None:
        self.file.write_text(json.dumps({**L.FULL, **some}))
        L._looked, L._stamp = -1e9, None


class LimitsTest(Case):
    def test_clean(self) -> None:
        self.assertEqual(L.clean(None), L.FULL)
        self.assertEqual(L.clean({"gpu": 3, "cpu": 400}), {"gpu": 10, "cpu": 100})
        self.assertEqual(L.clean({"gpu": "50", "cpu": True, "x": 1}), L.FULL)

    def test_file_is_read_again_and_a_broken_one_changes_nothing(self) -> None:
        self.put(gpu=40, cpu=30)
        self.assertEqual(L.now(), {"gpu": 40, "cpu": 30})
        self.file.write_text("{")
        L._looked = -1e9
        self.assertEqual(L.now()["gpu"], 40)
        self.file.unlink()
        L._looked = -1e9
        self.assertEqual(L.now(), L.FULL)

    def test_threads(self) -> None:
        with mock.patch.object(L.os, "cpu_count", return_value=16):
            self.assertEqual([L.working(15, p) for p in (100, 75, 50, 25, 10)], [15, 11, 7, 3, 1])
            self.assertEqual(L.working(2, 50, processes=8), 1)

    def test_rest(self) -> None:
        self.put(gpu=50)
        L.worked(time.perf_counter() - 0.2, 0.2)
        t = time.perf_counter()
        L.rest()
        self.assertAlmostEqual(time.perf_counter() - t, 0.2, delta=0.08)
        self.assertEqual(L.owed(), 0.0)

    def test_a_raised_limit_ends_the_rest(self) -> None:
        self.put(gpu=10)
        L.worked(time.perf_counter() - 1.0, 1.0)
        self.assertGreater(L.owed(), 5)
        self.put()
        t = time.perf_counter()
        L.rest()
        self.assertLess(time.perf_counter() - t, 0.1)

    def test_rests_do_not_shorten_the_launches(self) -> None:
        scan = types.SimpleNamespace(TARGET_LAUNCH_S=0.6, LONGEST_S=2.4)
        with mock.patch.dict(sys.modules, {"farm.hybrid.mage_cl": scan}), mock.patch.object(L, "_base", None):
            for percent, helped, k in ((50, False, 2), (10, False, 5), (10, True, 2), (100, True, 1)):
                L.helped = helped
                self.put(gpu=percent)
                L.now()
                self.assertAlmostEqual(scan.TARGET_LAUNCH_S, 0.6 * k)
                self.assertAlmostEqual(scan.LONGEST_S, 2.4 * k)
                self.assertLessEqual(scan.TARGET_LAUNCH_S * percent / 100, 0.6 + 1e-9)  # the card's own part


class EngineTest(Case):
    """A real kernel under the limits (pocl on a server without a card)."""

    def test_same_bits_and_the_share_of_the_time(self) -> None:
        try:
            import pyopencl as cl
        except ImportError:
            self.skipTest("no OpenCL")
        from farm.hybrid import cpu
        from farm.hybrid.test_cpu import engine, same

        real = cl.enqueue_nd_range_kernel
        try:
            L.install()
            e = engine("rogue", "combat")
            want = e.bare(0, 8192)
            self.put(gpu=40, cpu=50)
            L.now()
            before, t = L.slept, time.perf_counter()
            self.assertTrue(same(e.bare(0, 8192), want))
            took = time.perf_counter() - t
            self.assertAlmostEqual((L.slept - before) / took, 0.6, delta=0.12)
            with mock.patch.dict(os.environ, FARM_CPU="1", FARM_DATA=self.tmp.name):
                e.cpu = cpu.helper(e)
                for gpu, own in ((100, 100), (40, 100), (40, 10), (100, 10), (20, 50)):
                    self.put(gpu=gpu, cpu=own)
                    for _ in range(3):
                        self.assertTrue(same(e.bare(0, 8192), want), (gpu, own))
                    self.assertEqual(e.cpu.allowed, L.threads(e.cpu.threads))
                self.assertIsNotNone(e.cpu)
        finally:
            cl.enqueue_nd_range_kernel = real


if __name__ == "__main__":
    unittest.main()
