"""How much computing every item adds to a fight -> extract/item-cost.json {hero: {code: microseconds}}.

    python3.11 tools/item_cost.py [hero ...]        about a minute a class

Only the order of the scan uses it (farm/catalog.py _scan_order): the items with much work of their own come first, so
neighbouring sets share them and differ in light items. A graphics card runs 32 neighbouring fights in step and does the
work of every item any of them wears; the order alone makes it 1.5 - 4 times faster. No DPS depends on it. A new table
renumbers the sets, so a paused run made with the old one starts over.
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
OUT = ROOT / "extract" / "item-cost.json"


def measure(hero: str) -> dict[str, float]:
    from farm import runner as R
    from farm.hybrid import class_cl as C
    from one_slot_gpu import HEROES
    from sunken_sim.esc import ESC_ATTRS

    cfg = HEROES[hero]
    mod = importlib.import_module(cfg["module"])
    space, items = C.full_space(hero, cfg["class_name"], mod.TALENT_NAMES)
    out = {p.code: 0.0 for p in space.pieces}
    n, zero = 192, [0] * len(ESC_ATTRS)
    for _title, spec in cfg["specs"]:
        e = getattr(mod, cfg["engine"])(space, items, R.source_map(items), 5, None, spec)

        def cost(codes: list) -> float:
            args = ([e.picks_of(codes)] * n, [0] * n, [0] * n, [zero] * n)
            took = []
            for _ in range(5):
                t0 = time.perf_counter()
                e.pick(*args)
                took.append(time.perf_counter() - t0)
            return min(took) / n * 1e6

        cost([])
        bare = cost([])
        for code in out:
            out[code] += (cost([code]) - bare) / len(cfg["specs"])
    return {code: round(v, 1) for code, v in sorted(out.items())}


def main() -> int:
    from one_slot_gpu import HEROES

    table = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for hero in sys.argv[1:] or HEROES:
        table[hero] = measure(hero)
        top = sorted(table[hero], key=table[hero].get, reverse=True)
        print(hero, len(top), [(c, table[hero][c]) for c in top[:6]], flush=True)
        OUT.write_text(json.dumps(table, ensure_ascii=False, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
