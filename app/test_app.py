"""The app: settings, the queue's life of a run (with a stand-in for the simulator), the server's guards."""
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from app import jobs as J
from app import settings as S
from app.results import Results
from app.server import serve
from farm.catalog import own_parts
from farm.protocol import SPECS

GOOD = {"hero": "warrior", "spec": "fury", "top": 10}

# tools/run_opencl.py in miniature: writes runtime.json and a result, stops at request-stop
FAKE = r'''
import json,os,sys,time
a=dict(zip(sys.argv[1::2],sys.argv[2::2])); d=a["--data"]; mode=a.get("--mode","ok")
if mode=="preflight": json.dump({"status":"preflight-failed"},open(d+"/runtime.json","w")); sys.exit(2)
if mode=="crash": print("ValueError: boom"); sys.exit(1)
if mode=="slow":
    json.dump({"status":"running","N":10,"done":4,"status_text":"x\ncounted 4 · left 6\nbest DPS 12.5\nelapsed 0:01 · left 1:02:03\nfights"},open(d+"/runtime.json","w"))
    while not os.path.exists(d+"/request-stop"): time.sleep(.02)
    json.dump({"status":"stopped","N":10,"done":4,"result":{"errors":0}},open(d+"/runtime.json","w")); sys.exit(0)
os.makedirs(d+"/results",exist_ok=True); p=d+"/results/r.json"; open(p,"w").write("{}")
json.dump({"status":"complete","N":10,"done":10,"result":{"path":p,"errors":0,"left":0}},open(d+"/runtime.json","w"))
'''
REPORT = {"level": 15, "targets": 5, "top": 10, "done": 10, "hero": "warrior", "spec": "fury",
          "runs": {"mixed": [{"dps": 10.0, "sources": [["A", 10.0]], "items": [{"name": "x", "code": "I", "source": "shop"}]}], "shop": [], "drop": []}}


class SettingsTest(unittest.TestCase):
    def bad(self, text, **change):
        with self.assertRaisesRegex(S.Bad, text):
            S.check({**GOOD, **change})

    def test_defaults_and_limits(self):
        s = S.check(GOOD)
        self.assertEqual((s["targets"], s["boss"], s["polish"], s["pool"]), (5, False, True, "mixed"))
        self.bad("choose a class", hero="nobody")
        self.bad("choose a class", spec="fire")
        for top in (9, 251, "150", 10.5, True, None):
            self.bad("Items in the scan", top=top)
        self.bad("Targets", targets=11)
        self.bad("item pool", pool="all")
        self.bad("boss", boss="yes")

    def test_items(self):
        s = S.check({**GOOD, "add": ["I00N", "I052"], "force": ["I052"], "ban": ["I05V", "I0OO"]})
        self.assertEqual((s["add"], s["force"]), (["I00N"], ["I052"]))
        parts = own_parts(S.preset(s))
        self.assertEqual((parts["add"], parts["force"], parts["ban"][:2]), (("I00N",), ("I052",), ("I05V", "I0OO")))
        self.bad("cannot wear", add=["ZZZZ"])
        self.bad("both added and banned", add=["I00N"], ban=["I00N"])
        legs = [c for c, i in S.data()["items"].items() if i["kind"] == "leg" and c in S.data()["heroItems"]["warrior"]]
        self.bad("two legendaries", force=legs[:2])
        stack = next(c for c, i in S.data()["items"].items() if i["kind"] == "stack" and c in S.data()["heroItems"]["warrior"])
        self.bad("cannot be always worn", force=[stack])
        self.assertEqual(S.scenario(S.check({**GOOD, "boss": True, "moving": True})), "boss,moving")

    def test_talents_and_glyphs(self):
        d = S.data()
        lock = {"hero": "warlock", "spec": "affliction", "top": 10}
        pays = d["pays"]["warlock"]["affliction"]
        never = [c for c in d["talents"]["warlock"] if not pays[c][0]]
        partner = [c for c in d["talents"]["warlock"] if pays[c][0] and pays[c][1]]
        self.assertTrue(never and partner)
        s = S.check(lock)
        talents, glyphs = S.chosen(s)
        self.assertEqual(set(talents), set(d["talents"]["warlock"]) - set(never))
        self.assertEqual((s["on"], s["off"]), ([], []))
        # by default the scan keeps to the talents that pay alone, the polishing stage tries every chosen one
        self.assertEqual(own_parts(S.preset(s)), {"ban": tuple(c for c in pays if not pays[c][0])})
        self.assertEqual(set(own_parts(S.preset(S.check({**lock, "polish": False})))["add"]), set(partner))
        # switched by hand: on for the scan too, off for both; another class's talents are passed over
        alone = next(c for c in talents if not pays[c][1])
        s = S.check({**lock, "on": [never[0], "I0K2"], "off": [alone, glyphs[0], "I02F"]})
        self.assertEqual((s["on"], s["off"]), ([never[0]], [alone, glyphs[0]]))
        parts = own_parts(S.preset(s))
        self.assertEqual(parts["add"], (never[0],))
        self.assertTrue({alone, glyphs[0]} <= set(parts["ban"]))
        self.assertNotIn(never[0], parts["ban"])
        # the settings of the first version
        self.assertEqual(S.check({**lock, "ban": [alone, "I05V"]})["off"], [alone])
        self.bad("at least 3 must", **lock, off=glyphs[2:])
        self.bad("at least 3 must", **lock, off=talents[2:])
        S.check({**lock, "off": talents[3:]})

    def test_hero(self):
        s = S.check(GOOD)
        self.assertEqual((s["level"], s["esc_points"], S.esc_points(s), s["esc"]), (15, None, 30, []))
        s = S.check({**GOOD, "level": 7, "esc": ["luck", "crit"]})
        self.assertEqual((S.esc_points(s), s["esc"]), (14, ["crit", "luck"]))
        self.assertEqual(S.check({**GOOD, "esc": [e["id"] for e in S.data()["esc"]]})["esc"], [])
        self.bad("do not fit", esc=["crit"], esc_points=21)
        self.bad("Hero level", level=16)
        S.check({**GOOD, "level": 1, "off": S.chosen(S.check(GOOD))[1][1:]})  # a level 1 hero holds one glyph
        self.assertIn("--level", J.Queue.command.__code__.co_consts)

    def test_switched_off(self):
        gone = S.chosen(S.check(GOOD))[0][0]
        s = S.check({**GOOD, "gone": ["I0BR", gone]})
        before, after = own_parts(S.preset({**s, "gone": []})), own_parts(S.preset(s))
        self.assertEqual({k: v for k, v in after.items() if k != "drop"}, before)
        self.assertEqual(after["drop"], ("I0BR", gone))
        self.assertNotIn(gone, S.chosen(s)[0])
        self.bad("always worn", force=["I052"], gone=["I052"])

    def test_gains_of_every_table(self):
        from app.server import gains

        five, one = gains({}), gains({"targets": ["1"]})
        for hero in SPECS:
            for table in (five, one):
                self.assertGreater(len([1 for g in table[hero].values() if len(g) == len(SPECS[hero])]), 250)
        self.assertNotEqual(five["mage"], one["mage"])
        self.assertNotEqual(five["mage"], gains({"level": ["1"]})["mage"])
        for wrong in ({"targets": ["11"]}, {"targets": ["0"]}, {"level": ["x"]}):
            with self.assertRaises(S.Bad):
                gains(wrong)

    def test_pool_follows_targets(self):
        """A run takes the best items for its own number of targets."""
        from farm.catalog import load
        from farm.top import table

        for targets in (1, 2, 10):
            space, _ = load("mage", "frost", "mixed", None, 30, targets=targets)
            rows = sorted(table("mage", 15, targets)["items"], key=lambda r: -r["dps"][table("mage")["specs"].index("frost")])
            self.assertGreater(len({r["code"] for r in rows[:30]} & {p.code for p in space.pieces}), 27)
        one, ten = ({p.code for p in load("mage", "frost", "mixed", None, 30, targets=n)[0].pieces} for n in (1, 10))
        self.assertNotEqual(one, ten)

    def test_default_choice(self):
        d = S.data()
        for hero in SPECS:
            for i, spec in enumerate(SPECS[hero]):
                pays = d["pays"][hero][spec]
                self.assertLessEqual(set(d["talents"][hero]), set(pays))
                self.assertLessEqual(set(pays) - set(d["talents"][hero]), set(d["glyphs"]))
                s = S.check({"hero": hero, "spec": spec})
                talents, glyphs = S.chosen(s)
                self.assertGreaterEqual(min(len(talents), len(glyphs)), 5)

    def test_catalog_covers_every_class(self):
        d = S.data()
        self.assertEqual({h["id"]: {s["id"] for s in h["specs"]} for h in d["heroes"]}, {h: set(s) for h, s in SPECS.items()})
        names = [h["name"] for h in d["heroes"]]
        self.assertEqual(names, sorted(names))
        specs = {h["id"]: [s["id"] for s in h["specs"]] for h in d["heroes"]}
        self.assertEqual(specs["priest"], ["discipline", "holy", "shadow"])  # the levels of A0MH in the map
        self.assertEqual({h: tuple(s) for h, s in specs.items() if h != "priest"}, {h: s for h, s in SPECS.items() if h != "priest"})
        for hero in SPECS:
            self.assertTrue(set(d["heroItems"][hero]) <= set(d["items"]))
            self.assertGreater(len(d["heroItems"][hero]), 250)
            self.assertTrue(d["talents"][hero])

    def test_a_fault_names_its_class(self):
        good, bad = {"hero": "mage", "spec": "fire"}, {"hero": "warrior", "spec": "fury", "force": ["I0BR"], "ban": ["I0BR"]}
        with self.assertRaisesRegex(S.Bad, "^Warrior Fury: both added and banned"):
            S.check_all([good, bad])
        self.assertEqual([s["hero"] for s in S.check_all([good, {**bad, "ban": []}])], ["mage", "warrior"])

    def test_gains_follow_the_shown_specs(self):
        from app.server import gains
        from farm.top import table

        t, shown = table("priest"), gains({})["priest"]
        row = next(r for r in t["items"] if len(set(r["dps"])) == 3)
        shadow = round((row["dps"][t["specs"].index("shadow")] / t["bare"][t["specs"].index("shadow")] - 1) * 100, 1)
        self.assertEqual(shown[row["code"]][2], shadow)


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.mode = "ok"
        self.report_code = 0
        fake = self.root / "fake.py"
        fake.write_text(FAKE, encoding="utf-8")
        keep = J.Queue._process

        def command(q, job):
            return [J.python(), str(fake), "--data", str(q.folder(job)), "--mode", self.mode]

        def process(q, job, cmd, env):
            if "OUT" in env:
                if not self.report_code:
                    Path(env["OUT"]).write_text(json.dumps(REPORT), encoding="utf-8")
                return self.report_code
            return keep(q, job, cmd, env)

        for name, value in (("command", command), ("_process", process)):
            patch = mock.patch.object(J.Queue, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.q = J.Queue(self.root / "runs")
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.q.close)

    def wait(self, job, *status):
        end = time.time() + 20
        while time.time() < end:
            state = self.q.state(job)
            if state["status"] in status and self.q.current != job or state["status"] == "running" and "running" in status:
                return state
            time.sleep(0.02)
        self.fail(f"{job}: {self.q.state(job)}")

    def test_run_becomes_a_result(self):
        self.q.start()
        first, second = self.q.add([GOOD, {**GOOD, "spec": "arms", "boss": True}])
        self.wait(first, "done")
        self.wait(second, "done")
        rows = Results(self.q, self.root / "none").summaries()
        self.assertEqual({r["id"] for r in rows}, {first, second})
        self.assertEqual(rows[0]["pools"]["mixed"]["dps"], 10.0)
        self.assertNotIn("shop", rows[0]["pools"])
        self.assertFalse(self.q.busy)

    def test_all_or_none(self):
        with self.assertRaises(S.Bad):
            self.q.add([GOOD, {**GOOD, "top": 1}])
        self.assertEqual(self.q.ids(), [])
        with self.assertRaises(S.Bad):
            self.q.add([])

    def test_pause_resume_remove(self):
        self.mode = "slow"
        self.q.start()
        job = self.q.add([GOOD])[0]
        self.wait(job, "running")
        end = time.time() + 10
        while self.q.view(job).get("total") != 10 and time.time() < end:
            time.sleep(0.02)
        view = self.q.view(job)
        self.assertEqual((view["done"], view["best"], view["left"]), (4, "12.5", "1:02:03"))
        with self.assertRaises(S.Bad):
            self.q.remove(job)
        self.q.pause(job)
        self.assertGreater(self.wait(job, "paused")["seconds"], 0)
        self.mode = "ok"
        self.q.resume(job)
        self.wait(job, "done")
        self.q.remove(job)
        self.assertEqual(self.q.ids(), [])

    def test_failures_are_told_and_do_not_stop_the_queue(self):
        self.q.start()
        self.mode = "preflight"
        job = self.q.add([GOOD])[0]
        self.assertIn("accuracy check", self.wait(job, "failed")["note"])
        self.mode = "crash"
        self.q.resume(job)
        end = time.time() + 10
        while "boom" not in self.q.state(job)["note"] and time.time() < end:
            time.sleep(0.02)
        self.assertIn("ValueError: boom", self.q.state(job)["note"])
        self.mode, self.report_code = "ok", 1
        self.q.resume(job)
        end = time.time() + 10
        while "report was not built" not in self.q.state(job)["note"] and time.time() < end:
            time.sleep(0.02)
        self.report_code, self.mode = 0, "crash"  # the finished scan is not repeated, only the report
        self.wait(job, "failed")
        self.q.resume(job)
        self.wait(job, "done")

    def test_switch_off_while_running(self):
        self.mode = "slow"
        self.q.start()
        job, other = self.q.add([GOOD, {**GOOD, "spec": "arms"}])
        self.wait(job, "running")
        with self.assertRaises(S.Bad):
            self.q.off(job, ["nothing"])
        self.q.off(job, ["I0BR"])
        end = time.time() + 15
        while (self.q.state(job).get("relaunch") or self.q.state(job)["status"] != "running") and time.time() < end:
            time.sleep(0.02)
        self.assertEqual(self.q.settings(job)["gone"], ["I0BR"])
        self.assertEqual((self.q.state(job)["status"], self.q.state(other)["status"]), ("running", "queued"))  # ahead of the others
        self.assertIn("drop", own_parts(S.preset(self.q.settings(job))))
        self.q.cancel(job)
        while job in self.q.ids() and time.time() < end + 10:
            time.sleep(0.02)
        self.assertNotIn(job, self.q.ids())
        self.wait(other, "running")
        self.q.cancel(other)

    def test_cancel_and_move(self):
        a, b, c = self.q.add([GOOD, {**GOOD, "spec": "arms"}, {**GOOD, "spec": "protection"}])
        self.q.move(c, -1)
        self.assertEqual([v["id"] for v in self.q.views()], [a, c, b])
        self.q.move(a, -1)
        self.q.move(a, 1)
        self.assertEqual([v["id"] for v in self.q.views()], [c, a, b])
        self.q.off(a, ["I0BR"])  # a waiting run just starts without it
        self.assertEqual(self.q.settings(a)["gone"], ["I0BR"])
        self.q.cancel(a)
        self.assertEqual(self.q.ids(), sorted([b, c]))

    def test_view_tells_what_is_left(self):
        job = self.q.add([GOOD])[0]
        self.q.put(job, status="paused")
        scan = {"items": ["I00N", "I052", "I0BR"], "finished": 1, "share": 0.5, "forced": [], "talents": [], "glyphs": [], "repair": 0}
        path = self.q.folder(job) / "runtime.json"
        path.write_text(json.dumps({"N": 10, "done": 4, "scan": scan, "status_text": "x"}))
        got = self.q.view(job)["scan"]
        self.assertEqual((got["finished"], got["left"], got["share"]), (["I00N"], ["I052", "I0BR"], 0.5))
        self.assertTrue(got["talents"] and got["glyphs"])

    def test_interrupted_app(self):
        job = self.q.add([GOOD])[0]
        self.q.put(job, status="running")
        again = J.Queue(self.root / "runs")
        self.assertEqual(again.state(job)["status"], "paused")
        with self.assertRaises(KeyError):
            again.folder("../runs/" + job)

    def test_order(self):
        jobs = self.q.add([GOOD, {**GOOD, "spec": "arms"}, {**GOOD, "spec": "protection"}])
        self.q.first(jobs[2])
        self.assertEqual([v["id"] for v in self.q.views()][0], jobs[2])


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.queue = J.Queue(Path(self.tmp.name))
        self.server = serve(self.queue, 0)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def ask(self, path, body=None, **headers):
        data = None if body is None else json.dumps(body).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(self.url + path, data, headers), timeout=20) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_guards(self):
        self.assertEqual(self.ask("/api/queue")[0], 200)
        self.assertEqual(self.ask("/api/queue", Host="evil.example")[0], 403)
        self.assertEqual(self.ask("/api/queue", [GOOD])[0], 403)
        self.assertEqual(self.queue.ids(), [])
        own = {"X-Sunken-Sims": "1"}
        self.assertEqual(self.ask("/api/queue", [{**GOOD, "top": 5}], **own)[0], 400)
        self.assertEqual(self.ask("/api/queue", [GOOD], **own)[0], 200)
        job = self.queue.ids()[0]
        self.assertEqual(self.ask(f"/api/queue/{job}/remove", {}, **own)[0], 200)
        self.assertEqual(self.ask("/api/queue/none/remove", {}, **own)[0], 404)
        self.assertEqual(self.ask("/api/limits")[1], {"gpu": 100, "cpu": 100})
        self.assertEqual(self.ask("/api/limits", {"gpu": 60})[0], 403)
        self.assertEqual(self.ask("/api/limits", {"gpu": 60, "cpu": 5}, **own)[1], {"gpu": 60, "cpu": 10})
        self.assertEqual(self.ask("/api/limits")[1], {"gpu": 60, "cpu": 10})
        self.assertEqual(self.ask("/api/runs/none")[0], 404)

    def test_pages_and_old_reports(self):
        with urllib.request.urlopen(self.url + "/", timeout=20) as r:
            self.assertIn("app.js", r.read().decode())
        for path, kind in (("/app.js", "text/javascript"), ("/app.css", "text/css"), ("/icon.png", "image/png"), ("/api/data", "application/json")):
            with urllib.request.urlopen(self.url + path, timeout=20) as r:
                self.assertTrue(r.headers["Content-Type"].startswith(kind))
        code, rows = self.ask("/api/runs")
        old = [r for r in rows if r["old"]]
        self.assertGreater(len(old), 30)
        code, full = self.ask("/api/runs/" + old[0]["id"])
        self.assertIn("runs", full)
        self.assertEqual(self.ask(f"/api/runs/{old[0]['id']}/remove", {}, **{"X-Sunken-Sims": "1"})[0], 200)
        self.assertNotIn(old[0]["id"], [r["id"] for r in self.ask("/api/runs")[1]])


class PresetTest(unittest.TestCase):
    def test_pool_changes(self):
        from farm.catalog import load, own_parts

        with tempfile.TemporaryDirectory() as t, mock.patch.dict(os.environ, FARM_DATA=t):
            base, _ = load("warrior", "fury", "mixed", None, 10)
            codes = {p.code for p in base.pieces}
            gone, talent, glyph = "I0BR", base.talents[0], base.glyphs[0]
            late = next(c for c in S.data()["talents"]["warrior"] if c not in base.talents)
            self.assertIn(gone, codes)
            space, items = load("warrior", "fury", "mixed", f"add:I00N+{late};force:I052;ban:{gone}+{talent}+{glyph}", 10)
            have = {p.code for p in space.pieces}
            self.assertTrue({"I00N", "I052"} <= have)
            self.assertNotIn(gone, have)
            self.assertNotIn(talent, space.talents)
            self.assertEqual(set(space.talents), (set(base.talents) | {late}) - {talent})
            self.assertNotIn(glyph, space.glyphs)
            self.assertEqual(space.forced, ("I052",))
            self.assertTrue(all("I052" in space.decode(c)[0] for c in range(0, space.total, 501)))
            self.assertEqual(set(items), have)
        with self.assertRaises(RuntimeError):
            own_parts("add:A;ban:A")
        with self.assertRaises(RuntimeError):
            own_parts("nonsense")


if __name__ == "__main__":
    unittest.main()
