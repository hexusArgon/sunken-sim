"""Hybrid path tests. Run: python -m unittest farm.test_hybrid"""

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from farm import runner as cpu_runner
from farm.hybrid import HYBRID_WORKER, cpu_locked, detect
from farm.hybrid import runner as hybrid_runner
from farm.hybrid.device import DeviceInfo
from farm.hybrid.kernel import decode_rows, item_table, parity, stat_fields, totals_cpu, totals_device

from sunken_sim.library import Item

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    # Import once up front: patch.dict(sys.modules) below would otherwise drop
    # torch on exit, and re-importing its C extension crashes the process.
    import torch  # noqa: F401


class FakeSpace:
    slots = 3

    def __init__(self, builds):
        self.builds = builds
        self.total = len(builds)

    def decode(self, index):
        return self.builds[index], (), ()


def _items():
    return {
        "A": Item("A", "a", "", intel=10, crit=0.05, haste=0.1),
        "B": Item("B", "b", "", intel=3, potency=7, damage_pct=0.25),
        "C": Item("C", "c", "", mastery=4, cdr_pct=0.15, spell_crit=True),
    }


def _job(hero, spec, worker=HYBRID_WORKER):
    return {"id": "t", "fire_backend": "hybrid", "worker": worker, "hero": hero, "spec": spec, "pool": "mixed", "start": 0, "end": 0, "targets": 1}


class FallbackTest(unittest.TestCase):
    def test_cpu_env(self):
        with mock.patch.dict(os.environ, {"FARM_HYBRID_DEVICE": "cpu"}):
            self.assertEqual(detect("mage", "fire").kind, "cpu")

    def test_no_directml_falls_back(self):
        with mock.patch.dict(os.environ, {"FARM_HYBRID_DEVICE": "auto"}), \
             mock.patch.dict(sys.modules, {"torch_directml": None}):
            info = detect("mage", "fire")
        self.assertEqual(info.kind, "cpu")
        self.assertIn("not available", info.reason)

    def test_forced_dml_without_directml_raises(self):
        with mock.patch.dict(os.environ, {"FARM_HYBRID_DEVICE": "dml"}), \
             mock.patch.dict(sys.modules, {"torch_directml": None}):
            with self.assertRaises(RuntimeError):
                detect("mage", "fire")

    def test_hybrid_runs_cpu_fights(self):
        """Non-locked hybrid still hands fights to the old CPU run_job."""
        with mock.patch.dict(os.environ, {"FARM_HYBRID_DEVICE": "cpu"}), \
             mock.patch.object(cpu_runner, "run_job", return_value={"done": 1}) as old, \
             mock.patch("farm.catalog.load", return_value=(FakeSpace([("A", "B", "C")]), _items())), \
             mock.patch.object(hybrid_runner, "fight_check", side_effect=RuntimeError("no fights here")):
            ticks = []
            out = hybrid_runner.run_job(_job("paladin", "retribution"), {}, ticks.append)
        self.assertEqual(out, {"done": 1})
        old.assert_called_once()
        self.assertEqual(ticks[0]["hybrid"]["device"], "cpu")
        self.assertFalse(ticks[0]["hybrid"]["gpu_fights"])
        self.assertEqual(ticks[0]["hybrid"]["fallback"], "FARM_HYBRID_DEVICE=cpu")


class KernelParityTest(unittest.TestCase):
    def setUp(self):
        self.items = _items()
        self.fields = stat_fields(Item)
        self.space = FakeSpace([("A", "B", "C"), ("A", "A", "A"), ("B",), ("C", "B")])
        self.index, self.table = item_table(self.items, self.fields)
        self.rows = decode_rows(self.space, self.index, 0, self.space.total)

    def test_fields_skip_bools(self):
        self.assertIn("intel", self.fields)
        self.assertIn("crit", self.fields)
        self.assertNotIn("spell_crit", self.fields)
        self.assertNotIn("rawcode", self.fields)

    def test_cpu_reference(self):
        out = totals_cpu(self.table, self.rows)
        col = self.fields.index("intel")
        self.assertEqual([row[col] for row in out], [13.0, 30.0, 3.0, 3.0])
        col = self.fields.index("haste")
        self.assertAlmostEqual(out[1][col], 0.3)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_torch_cpu_parity(self):
        from farm.hybrid.device import DeviceInfo

        ok, worst = parity(totals_cpu(self.table, self.rows), totals_device(self.table, self.rows, DeviceInfo("cpu", "cpu")))
        self.assertTrue(ok, worst)

    def test_dml_parity_if_present(self):
        info = detect("mage", "fire")
        if not info.gpu:
            self.skipTest(f"no DirectML: {info.reason}")
        ok, worst = parity(totals_cpu(self.table, self.rows), totals_device(self.table, self.rows, info))
        self.assertTrue(ok, worst)

    def test_parity_detects_mismatch(self):
        ref = totals_cpu(self.table, self.rows)
        bad = [list(row) for row in ref]
        bad[0][0] += 1.0
        self.assertFalse(parity(ref, bad)[0])


def _sample(hero, spec, n, seed, points_every=3):
    from farm.catalog import load
    from sunken_sim.esc import apply_points, empty_points
    from sunken_sim.shadow import Build
    import random

    space, items = load(hero, spec, "mixed", None, 80)
    rng = random.Random(seed)
    builds = []
    for i in range(n):
        equipped = tuple(items[c] for c in space.decode(rng.randrange(space.total))[0])
        talents = frozenset(rng.sample(list(space.talents), space.picks_with)) if i % 2 else frozenset()
        glyphs = frozenset(rng.sample(list(space.glyphs), space.glyph_picks)) if i % 4 == 3 else frozenset()
        build = Build(talents, glyphs, equipped, 0, 0, 0, 0)
        if i % points_every == 0:
            points = empty_points()
            for name in list(points):
                points[name] = rng.randrange(0, 4)
            build = apply_points(build, points)
        builds.append(build)
    return builds


class RegistryTest(unittest.TestCase):
    """farm.hybrid.registry: one status per hero/spec, Arcane locked."""

    def test_statuses(self):
        from farm.hybrid import registry

        # the Mage has no Python fight model (2026-12-04): no hybrid engine, it runs on OpenCL only
        self.assertEqual(registry.status("mage", "fire"), registry.CPU)
        for spec in registry.PRIEST_SPECS:
            self.assertEqual(registry.status("priest", spec), registry.GPU_TIMELINE)
        # every real spec is ported; cpu-only is what an unknown spec falls back to
        self.assertEqual(registry.status("paladin", "no_such_spec"), registry.CPU)
        for hero, (specs, _cls) in registry.KIND_HEROES.items():
            for spec in specs:
                self.assertEqual(registry.status(hero, spec), registry.GPU_TIMELINE)
        self.assertFalse(registry.gpu_engine_for("mage", "fire"))
        self.assertTrue(registry.gpu_engine_for("priest", "holy"))

    def test_matrix_covers_every_class(self):
        from farm.hybrid import registry

        table = registry.matrix()
        heroes = {row["hero"] for row in table}
        self.assertEqual(heroes, set(registry.MODULES))
        self.assertTrue(all(row["status"] in registry.STATUSES for row in table))
        locked = [(r["hero"], r["spec"]) for r in table if r["status"] == registry.LOCKED]
        self.assertEqual(locked, [])

    def test_make_engine_refuses(self):
        from farm.hybrid import registry
        from farm.hybrid.device import DeviceInfo

        with self.assertRaises(ValueError):
            registry.make_engine(DeviceInfo("cpu", "cpu"), "mage", "fire", 5)
        with self.assertRaises(ValueError):
            registry.make_engine(DeviceInfo("cpu", "cpu"), "paladin", "no_such_spec", 5)

    def test_cpu_only_spec_runs_old_fights(self):
        with mock.patch.dict(os.environ, {"FARM_HYBRID_DEVICE": "cpu"}), \
             mock.patch.object(cpu_runner, "run_job", return_value={"done": 1}) as old, \
             mock.patch.object(hybrid_runner, "prep_check", return_value={"parity": True}), \
             mock.patch("farm.catalog.load", return_value=(FakeSpace([("A", "B", "C")]), _items())), \
             mock.patch.object(hybrid_runner, "fight_check") as check:
            ticks = []
            hybrid_runner.run_job(_job("paladin", "no_such_spec"), {}, ticks.append)
        check.assert_not_called()
        self.assertNotIn("eval_fn", old.call_args.kwargs)
        self.assertEqual(ticks[0]["hybrid"]["status"], "cpu-only")
        self.assertFalse(ticks[0]["hybrid"]["gpu_fights"])

    def test_priest_passes_engine_eval_span(self):
        from farm.hybrid import engine

        with mock.patch("farm.hybrid.mage_priest_preflight.isolated_preflight", return_value={"ok": True, "meta": {"device": "dml", "name": "fixture"}, "lifecycle": {"exited": True, "exitcode": 0}}), \
             mock.patch.object(cpu_runner, "run_job", return_value={"done": 1}) as old, \
             mock.patch.object(hybrid_runner, "prep_check", return_value={"parity": True}), \
             mock.patch("farm.catalog.load", return_value=(FakeSpace([("A", "B", "C")]), _items())), \
             mock.patch.object(hybrid_runner, "fight_check", return_value={"ok": True, "n": 1}):
            ticks = []
            hybrid_runner.run_job(_job("priest", "shadow"), {}, ticks.append)
        self.assertIs(old.call_args.kwargs.get("eval_fn"), engine.eval_span)
        self.assertEqual(ticks[0]["hybrid"]["status"], "gpu-timeline")


class EngineFallbackTest(unittest.TestCase):
    """farm.hybrid.engine.eval_span: a worker that fails its self-check runs the old eval_span."""

    def tearDown(self):
        from farm.hybrid import engine

        engine.reset()

    def _run(self, gpu_value):
        from farm.hybrid import engine, registry

        class Fake(engine.BatchFights):
            def dps_many(self, builds):
                return [gpu_value] * len(builds)

        engine.reset()
        sub = {"start": 0, "done": 1, "fights": 1, "hits": [], "errors": 0, "error": ""}
        with mock.patch.multiple(
            cpu_runner, _HERO="priest", _SPEC="shadow", _TARGETS=5, _SPACE=FakeSpace([("A", "B", "C")]),
            _ITEMS=_items(), _SOURCES={}, _STOP=None, create=True,
        ), mock.patch.object(cpu_runner, "eval_span", return_value=sub) as old, \
             mock.patch.object(cpu_runner, "claim_item_bars", return_value=False), \
             mock.patch.object(registry, "make_engine", return_value=Fake()), \
             mock.patch("farm.hybrid.device.detect", return_value=DeviceInfo("dml", "fixture")), \
             mock.patch.object(registry, "cpu_dps", return_value=100.0):
            out = engine.eval_span(0, 1)
        return out, old, engine._ENGINE_STATE

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_self_check_mismatch_falls_back(self):
        out, old, state = self._run(101.0)
        old.assert_called_once()
        self.assertEqual(state, "cpu")
        self.assertEqual(out["done"], 1)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_self_check_match_stays_gpu(self):
        out, old, state = self._run(100.0)
        old.assert_not_called()
        self.assertEqual(state, "gpu")
        self.assertEqual(out["fights"], 1)


class PriestTest(unittest.TestCase):
    """GPU compile stage for Priest (farm.hybrid.priest) vs the CPU sim."""

    def _parity(self, info):
        from farm.hybrid import registry
        from farm.hybrid.engine import compare

        for spec in registry.PRIEST_SPECS:
            with self.subTest(spec=spec):
                try:
                    builds = _sample("priest", spec, 16, 11)
                except Exception as exc:  # catalog cache missing on this box
                    self.skipTest(f"catalog: {exc}")
                ref = [registry.cpu_dps("priest", spec, 5, b) for b in builds]
                got = registry.make_engine(info, "priest", spec, 5).dps_many(builds)
                res = compare(ref, got)
                self.assertTrue(res["ok"], res)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_priest_torch_cpu_parity(self):
        from farm.hybrid.device import DeviceInfo

        self._parity(DeviceInfo("cpu", "cpu"))

    def test_priest_dml_parity_if_present(self):
        info = detect("priest", "shadow")
        if not info.gpu:
            self.skipTest(f"no DirectML: {info.reason}")
        self._parity(info)


if __name__ == "__main__":
    unittest.main()