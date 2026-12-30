"""The time forecast: the model, its sources, learning from samples and runs, and the queue's part of it."""
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from app import forecast as F
from app import jobs as J
from app import settings as S
from app.server import forecast as plan_of

REF = {"specs": {f"warrior/{s}": dict(row_s=r, refine_s=.01, launch_s=1e-3, fight_s=1e-6, preflight_s=1., start_s=2.)
                 for s, r in (("fury", 1e-7), ("arms", 2e-7))},
       "targets": {"1": .5, "5": 1., "8": 1.6}, "polish": {"fights": 1e6, "launches": 1e4}, "gate": [50., 100.], "refine_fights": 1000}
SAMPLE = dict(device="card", row_s=3e-7, refine_s=.03, launch_s=2e-3, fight_s=2e-6, preflight_s=1.5, start_s=3., refine_fights=900)


def fury(**change):
    return S.check({"hero": "warrior", "spec": "fury", "top": 150, **change})


class ForecastTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patch = mock.patch.object(F, "reference", lambda: json.loads(json.dumps(REF)))
        patch.start()
        self.addCleanup(patch.stop)
        self.f = F.Forecast(self.root)

    def test_nothing_known(self):
        self.assertIsNone(self.f.predict(fury(), 10**9))

    def test_sample_near_and_rough(self):
        self.f.learn_measure(fury(), SAMPLE)
        p = self.f.predict(fury(), 10**10)
        gate = F.refined(10**10, REF)
        self.assertEqual(p["source"], "measure")
        self.assertAlmostEqual(p["parts"]["scan"], 3000)
        self.assertAlmostEqual(p["parts"]["refine"], gate * .03)
        self.assertAlmostEqual(p["parts"]["polish"], 22)
        self.assertAlmostEqual(p["fights"], 10**10 + gate * 900 + 1e6, delta=1)
        self.assertAlmostEqual(p["seconds"], sum(p["parts"].values()))
        self.assertTrue(p["low"] < p["seconds"] < p["high"])
        self.assertEqual(self.f.predict(fury(polish=False), 10**10)["parts"]["polish"], 0)
        near = self.f.predict(fury(targets=1), 10**10)
        self.assertEqual((near["source"], round(near["parts"]["scan"])), ("near", 1500))
        # this computer is three times slower than the reference, Arms costs twice Fury there
        rough = self.f.predict(fury(spec="arms"), 10**10)
        self.assertEqual((rough["source"], round(rough["parts"]["scan"])), ("rough", 6000))
        self.assertEqual(self.f.measured(), ["warrior/fury"])
        again = F.Forecast(self.root)
        self.assertEqual(again.predict(fury(), 10**10)["seconds"], p["seconds"])

    def test_old_kernel_and_other_card(self):
        self.f.learn_measure(fury(), SAMPLE)
        self.f.codes["warrior"] = "changed"
        self.assertIsNone(self.f.predict(fury(), 10**9))
        self.f.learn_measure(fury(spec="arms"), {**SAMPLE, "device": "new card"})
        self.assertEqual(len(self.f.data["specs"]), 1)

    def test_learns_from_a_run(self):
        s, total = fury(workers=4), 10**9
        self.f.learn_measure(s, SAMPLE)
        before = self.f.predict(s, total)
        timing = dict(rows=total, fights=total + 1800 * 1000, refined=1800, bare_s=4 * 400., refine_s=4 * 90., first_s=20., scan_s=500.,
                      resumed=False, preflight_s=1.)
        result = {"timing": timing, "polish": {"fights": 2_000_000, "launches": 20_000, "seconds": 80., "stopped": False}}
        actual = 1 + 1 + 500 + 80 + 12
        self.f.learn_run(s, total, result, 12., "card", before, actual)
        after = self.f.predict(s, total)
        self.assertEqual(after["source"], "run")
        self.assertAlmostEqual(after["seconds"], actual, delta=0.02 * actual)
        self.assertEqual(self.f.data["runs"][0]["source"], "measure")
        # a paused or partial run teaches nothing
        saved = json.dumps(self.f.data)
        self.f.learn_run(s, total, {"timing": {**timing, "resumed": True}}, 1., "card", None, 1.)
        self.f.learn_run(s, total + 1, result, 1., "card", None, 1.)
        self.assertEqual(json.dumps(self.f.data), saved)

    def test_spread_follows_the_runs(self):
        self.f.data["runs"] = [dict(source="measure", seconds=100, actual=100 * k) for k in (1.0, 1.02, .98, 1.05, 1.1)]
        self.assertAlmostEqual(self.f.spread("measure"), 1.1)
        self.assertEqual(self.f.spread("rough"), F.SPREAD["rough"])

    def test_left_follows_the_pace(self):
        s, total = fury(), 10**10
        self.f.learn_measure(s, SAMPLE)
        p = self.f.predict(s, total)
        half = self.f.left(s, p, None, 0, total // 2)
        self.assertLess(half, p["seconds"])
        first, now, done = (1000.0, total // 10), 1000.0 + 600, total // 2
        model = self.f.spent(s, p, done) - self.f.spent(s, p, first[1])
        tail = p["parts"]["polish"] + p["parts"]["report"]
        self.assertAlmostEqual(self.f.left(s, p, first, now, done), (half - tail) * 600 / model + tail)
        self.assertAlmostEqual(self.f.left(s, p, first, now, total), tail)

    def test_gate(self):
        self.assertEqual(F.refined(30, REF), 30)
        self.assertGreater(F.refined(10**10, REF), F.refined(10**6, REF))
        self.assertLess(F.refined(10**10, REF), 5000)
        self.assertTrue(math.isfinite(F.refined(0, REF)))

    def test_queue_and_form(self):
        with mock.patch.dict(F._TOTALS, {F._size_key(fury()): 10**9}, clear=True):
            q = J.Queue(self.root / "runs")
            self.assertEqual(plan_of(q, [fury()])["missing"], 1)
            q.forecast.learn_measure(fury(), SAMPLE)
            both = plan_of(q, [fury(), fury(spec="arms")])  # Arms takes Fury's size
            self.assertEqual((both["missing"], both["sources"]["measure"], both["sources"]["rough"]), (0, 1, 1))
            self.assertAlmostEqual(both["seconds"], sum(r["seconds"] for r in both["runs"]))
            self.assertLess(both["high"], sum(r["high"] for r in both["runs"]) + 1e-6)
            job = q.add([fury()])[0]
            self.assertAlmostEqual(q.view(job)["eta"]["left"], both["runs"][0]["seconds"])
            q.put(job, status="running", began=time.time())
            (q.root / job / "runtime.json").write_text(json.dumps(
                {"N": 10**9, "done": 5 * 10**8, "status_text": "x", "started_unix": time.time(), "updated_unix": time.time()}))
            q.sample(job)
            self.assertIn(job, q.pace)
            self.assertLess(q.view(job)["eta"]["left"], both["runs"][0]["seconds"])

    def test_load_limits(self):
        q, card, both = J.Queue(self.root / "runs"), fury(cpu=False), fury(cpu=True)
        for s in (card, both):
            q.forecast.learn_measure(s, SAMPLE if s is card else {**SAMPLE, "row_s": 2e-7, "refine_s": .01})
        full = {k: q.forecast.predict(s, 10**10)["parts"]["scan"] for k, s in (("card", card), ("both", both))}
        with mock.patch.object(F.os, "cpu_count", return_value=16):
            self.assertEqual(q.set_limits({"gpu": 50}), {"gpu": 50, "cpu": 100})
            self.assertAlmostEqual(q.forecast.predict(card, 10**10)["parts"]["scan"], 2 * full["card"])
            # the processor made a third of the speed and goes on at its own pace: 2/3 / 2 + 1/3
            self.assertAlmostEqual(q.forecast.predict(both, 10**10)["parts"]["scan"], full["both"] / (2 / 3))
            q.set_limits({"cpu": 50})
            self.assertAlmostEqual(q.forecast.predict(both, 10**10)["parts"]["scan"], full["both"] / (1 / 3 + 7 / 15 / 3))
            # a sample taken under limits is stored as if there were none
            q.forecast.data["specs"].clear()
            q.forecast.learn_measure(card, {**SAMPLE, "row_s": 6e-7})
            self.assertAlmostEqual(q.forecast.data["specs"][q.forecast.key(card)]["row_s"], 3e-7)
        self.assertEqual(J.Queue(self.root / "runs").forecast.load, {"gpu": 50, "cpu": 50})
        self.assertEqual(q.speed()["limits"], {"gpu": 50, "cpu": 50})
        q.limits_at = q.limits()
        q.set_limits({"cpu": 50})
        self.assertIsNotNone(q.limits_at)
        q.set_limits({"cpu": 60})
        self.assertIsNone(q.limits_at)

    def test_measure_list(self):
        q = J.Queue(self.root / "runs")
        self.assertEqual(q.measure([fury(), fury(), fury(spec="arms")]), 2)
        q.measure_stop()
        self.assertEqual(q.speed()["waiting"], 0)
        q.forecast.learn_measure(fury(), SAMPLE)
        self.assertEqual(q.measure([fury()]), 0)

    def test_sample_is_taken_and_a_failure_is_told(self):
        q = J.Queue(self.root / "runs")
        self.addCleanup(q.close)
        fake = self.root / "fake.py"
        real = J.subprocess.Popen

        def popen(cmd, **kw):
            return real([cmd[0], str(fake)], **{k: v for k, v in kw.items() if k != "cwd"})

        fake.write_text(f"print('noise'); print({json.dumps(json.dumps(SAMPLE))})")
        with mock.patch.object(J.subprocess, "Popen", popen):
            q.start()
            q.measure([fury()])
            self.until(lambda: q.speed()["known"] == ["warrior/fury"])
            fake.write_text("raise ValueError('no card')")
            q.measure([fury(spec="arms")])
            self.until(lambda: "no card" in q.speed()["note"])

    def until(self, ready):
        end = time.time() + 15
        while time.time() < end:
            if ready():
                return
            time.sleep(0.02)
        self.fail("timed out")


if __name__ == "__main__":
    unittest.main()
