"""One-slot item and talent DPS for Priest, Paladin and Mage. Five targets, no skill points.

    python3.11 extract/one_slot_classes.py           # all three
    python3.11 extract/one_slot_classes.py mage      # only the Mage block (exact OpenCL kernel), the others kept
    python3.11 extract/one_slot_classes.py paladin   # only the Paladin block (exact OpenCL kernel)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from sunken_sim.library import load_items
from sunken_sim.search import LEGENDARIES, TALENTS as PRIEST_TALENTS, ignored_item_names, pools_for
from sunken_sim.shadow import ORB_MODE, Build

PRIEST_SPECS = (("Shadow", "shadow"), ("Discipline", "discipline"), ("Holy", "holy"))
PALADIN_SPECS = (("Retribution", "retribution"), ("Protection", "protection"), ("Holy", "holy"))
MAGE_SPECS = (("Frost", "frost"), ("Arcane", "arcane"), ("Fire", "fire"))


def catalog_items(hero: str) -> list[tuple[str, str, str, object]]:
    ban = ignored_item_names(hero)
    shop, drop, legs = pools_for(load_items(), hero)
    shop_ids = {item.rawcode for item in shop}
    rows = []
    seen = set()
    for item in shop + drop + legs:
        if item.rawcode in seen or item.name in ban:
            continue
        seen.add(item.rawcode)
        label = item.name
        if item.rawcode in ORB_MODE:
            label = f"{item.name} ({ORB_MODE[item.rawcode]})"
        if item.rawcode in LEGENDARIES:
            source = "Legendary"
        elif item.rawcode in shop_ids:
            source = "Shop"
        else:
            source = "Drop"
        rows.append((label, item.rawcode, source, item))
    return rows


def tip_of(code: str, items: dict) -> str:
    item = items.get(code)
    return item.tip if item is not None else ""


def fight_priest(build: Build, spec: str) -> float:
    from sunken_sim.shadow import simulate

    return simulate(build, 5, spec=spec, use_history=False).dps


def measure_gpu(hero: str, class_name: str, module: str, engine: str, specs) -> dict:
    """A class block on its exact OpenCL kernel (GPU-only classes): same rows, rounding and order as measure()."""
    import importlib

    from farm import runner as R
    from farm.hybrid import class_cl as C
    from sunken_sim.esc import ESC_ATTRS

    M = importlib.import_module(module)
    by_code = {item.rawcode: item for item in load_items()}
    space, items = C.full_space(hero, class_name, M.TALENT_NAMES)
    engines = {spec: getattr(M, engine)(space, items, R.source_map(items), 5, None, spec) for _t, spec in specs}
    zero = [0] * len(ESC_ATTRS)

    def run(builds):
        """[(codes, talents)] -> per build the rounded DPS of every spec"""
        cols = []
        for _t, spec in specs:
            e = engines[spec]
            dps, _g, status = e.pick([e.picks_of(c) for c, _ in builds], [e.talent_mask(t) for _, t in builds],
                                     [0] * len(builds), [zero] * len(builds))
            if status.any():
                raise SystemExit(f"{hero} {spec}: kernel declined {int((status != 0).sum())} one-slot rows")
            cols.append([round(float(d), 1) for d in dps])
        return [list(row) for row in zip(*cols)]

    rows = catalog_items(class_name)
    talents = sorted(M.TALENT_NAMES.items(), key=lambda pair: pair[1])
    out = run([((), ())] + [((code,), ()) for _l, code, _s, _i in rows] + [((), (code,)) for code, _n in talents])
    bare, item_dps, talent_dps = out[0], out[1:1 + len(rows)], out[1 + len(rows):]
    print(class_name, "bare", bare, flush=True)
    item_rows = [{"name": label, "tip": item.tip, "code": rawcode, "source": source, "dps": numbers}
                 for (label, rawcode, source, item), numbers in zip(rows, item_dps)]
    item_rows.sort(key=lambda row: (-row["dps"][0], row["name"]))
    talent_rows = [{"name": name, "tip": tip_of(code, by_code), "dps": numbers}
                   for (code, name), numbers in zip(talents, talent_dps)]
    talent_rows.sort(key=lambda row: (-row["dps"][0], row["name"]))
    return {"specs": [title for title, _spec in specs], "bare": bare, "items": item_rows, "talents": talent_rows}


def measure_mage() -> dict:
    """The Mage block on the exact OpenCL kernel (the Python model was removed 2026-12-04)."""
    return measure_gpu("mage", "Mage", "farm.hybrid.mage_cl", "MageCL", MAGE_SPECS)


def measure_paladin() -> dict:
    """The Paladin block on the exact OpenCL kernel (the Python model was removed 2026-12-08)."""
    return measure_gpu("paladin", "Paladin", "farm.hybrid.paladin_cl", "PaladinCL", PALADIN_SPECS)


def measure(hero: str, specs, talents: dict, fight) -> dict:
    by_code = {item.rawcode: item for item in load_items()}
    bare = [round(fight(Build(frozenset(), frozenset(), (), 0, 0, 0, 0), spec), 1) for _title, spec in specs]
    print(hero, "bare", bare, flush=True)
    item_rows = []
    for label, rawcode, source, item in catalog_items(hero):
        numbers = [round(fight(Build(frozenset(), frozenset(), (item,), 0, 0, 0, 0), spec), 1) for _t, spec in specs]
        item_rows.append({"name": label, "tip": item.tip, "code": rawcode, "source": source, "dps": numbers})
        print(hero, "item", label, numbers, flush=True)
    item_rows.sort(key=lambda row: (-row["dps"][0], row["name"]))
    talent_rows = []
    for code, name in sorted(talents.items(), key=lambda pair: pair[1]):
        numbers = [round(fight(Build(frozenset({code}), frozenset(), (), 0, 0, 0, 0), spec), 1) for _t, spec in specs]
        talent_rows.append({"name": name, "tip": tip_of(code, by_code), "dps": numbers})
        print(hero, "talent", name, numbers, flush=True)
    talent_rows.sort(key=lambda row: (-row["dps"][0], row["name"]))
    return {
        "specs": [title for title, _spec in specs],
        "bare": bare,
        "items": item_rows,
        "talents": talent_rows,
    }


def main() -> None:
    out = Path(__file__).with_name("one-slot-classes.json")
    if sys.argv[1:] in (["mage"], ["paladin"]):
        payload = json.loads(out.read_text(encoding="utf-8"))
        if sys.argv[1] == "mage":
            payload["Mage"] = measure_mage()
        else:
            payload["Paladin"] = measure_paladin()
        out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        print("wrote", out, f"({sys.argv[1]} block)", flush=True)
        return
    payload = {
        "Priest": measure("Priest", PRIEST_SPECS, PRIEST_TALENTS, fight_priest),
        "Paladin": measure_paladin(),
        "Mage": measure_mage(),
    }
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
