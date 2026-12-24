"""One-slot DPS of every item and talent at hero levels 1..14 (level 15 is in the tables of tools/one_slot_gpu.py).

    python3.11 tools/one_slot_levels.py [level ...]        about two minutes a level on two CPU cores

-> extract/one-slot-levels.json {level: {hero: {"bare": [per spec], "items": {code: [...]}, "talents": {code: [...]}}}}. The
top-N pool of a run at another level is chosen from here (farm/top.py table), and the app shows these gains.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
OUT = ROOT / "extract" / "one-slot-levels.json"


def measure(job: tuple[str, str]) -> tuple[str, str, dict]:
    level, hero = job
    os.environ["FARM_LEVEL"] = level
    from farm import runner as R
    from farm.hybrid import class_cl as C
    from farm.top import table
    from one_slot_gpu import HEROES, TARGETS
    from sunken_sim.esc import ESC_ATTRS

    cfg, t = HEROES[hero], table(hero)
    mod = importlib.import_module(cfg["module"])
    space, items = C.full_space(hero, cfg["class_name"], mod.TALENT_NAMES)
    have = {p.code for p in space.pieces}
    codes = [r["code"] for r in t["items"] if r["code"] in have]
    talents = [r["code"] for r in t["talents"] if r["code"] in mod.TALENT_NAMES]
    cases = [((), ())] + [((c,), ()) for c in codes] + [((), (c,)) for c in talents]
    columns = []
    for _title, spec in cfg["specs"]:
        e = getattr(mod, cfg["engine"])(space, items, R.source_map(items), TARGETS, None, spec)
        dps, _g, status = e.pick([e.picks_of(i) for i, _t in cases], [e.talent_mask(x) for _i, x in cases],
                                 [0] * len(cases), [[0] * len(ESC_ATTRS)] * len(cases))
        if status.any():
            raise SystemExit(f"{hero} {spec} level {level}: kernel declined a row")
        columns.append([round(float(d), 1) for d in dps])
    rows = [list(r) for r in zip(*columns)]
    n = len(codes)
    return level, hero, {"bare": rows[0], "items": dict(zip(codes, rows[1:n + 1])), "talents": dict(zip(talents, rows[n + 1:]))}


def main() -> None:
    from one_slot_gpu import HEROES

    levels = sys.argv[1:] or [str(n) for n in range(1, 15)]
    data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for level, hero, got in pool.map(measure, [(lv, h) for lv in levels for h in HEROES]):
            data.setdefault(level, {})[hero] = got
            print(level, hero, got["bare"], flush=True)
    OUT.write_text(json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
