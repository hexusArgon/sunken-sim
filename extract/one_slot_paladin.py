"""One-slot Paladin screen: each talent alone, each allowed item in one slot, 5 targets.

Exact OpenCL kernel (farm/hybrid/paladin_cl.py; the Python model was removed 2026-12-08): same rows, rounding and
order as the Python screen it replaces.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from sunken_sim.library import load_items
from sunken_sim.search import LEGENDARIES, pools_for
from sunken_sim.shadow import ORB_MODE

SPECS = (("Retribution", "retribution"), ("Protection", "protection"), ("Holy", "holy"))


def main() -> None:
    from farm import runner as R
    from farm.hybrid import class_cl as C, paladin_cl as M
    from sunken_sim.esc import ESC_ATTRS

    TALENTS = M.TALENT_NAMES
    shop, drop, legs = pools_for(load_items(), "Paladin")
    shop_ids = {item.rawcode for item in shop}
    items = []
    seen = set()
    for item in shop + drop + legs:
        if item.rawcode in seen:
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
        items.append((label, item.rawcode, source, item))

    space, by_code = C.full_space("paladin", "Paladin", TALENTS)
    engines = {spec: M.PaladinCL(space, by_code, R.source_map(by_code), 5, None, spec) for _t, spec in SPECS}
    zero = [0] * len(ESC_ATTRS)

    def run(builds):
        """[(codes, talents)] -> per spec title the DPS of every build"""
        out = {}
        for title, spec in SPECS:
            e = engines[spec]
            dps, _g, status = e.pick([e.picks_of(c) for c, _ in builds], [e.talent_mask(t) for _, t in builds],
                                     [0] * len(builds), [zero] * len(builds))
            if status.any():
                raise SystemExit(f"paladin {spec}: kernel declined {int((status != 0).sum())} one-slot rows")
            out[title] = [float(d) for d in dps]
        return out

    talents = sorted(TALENTS.items(), key=lambda pair: pair[1])
    builds = [((), ())] + [((), (code,)) for code, _n in talents] + [((code,), ()) for _l, code, _s, _i in items]
    dps = run(builds)
    bare = {title: round(dps[title][0], 1) for title, _spec in SPECS}
    talent_rows = [["Талант", "Retribution DPS", "Protection DPS", "Holy DPS"]]
    talent_rows.append(["Без таланта", bare["Retribution"], bare["Protection"], bare["Holy"]])
    for k, (code, name) in enumerate(talents):
        row = [name] + [round(dps[title][1 + k], 1) for title, _spec in SPECS]
        talent_rows.append(row)
    item_rows = [["Предмет", "Код", "Источник", "Retribution DPS", "Protection DPS", "Holy DPS"]]
    item_rows.append(["Без предмета", "", "", bare["Retribution"], bare["Protection"], bare["Holy"]])
    for k, (label, rawcode, source, _item) in enumerate(items):
        j = 1 + len(talents) + k
        item_rows.append([label, rawcode, source] + [round(dps[title][j], 1) for title, _spec in SPECS])
    item_rows[2:] = sorted(item_rows[2:], key=lambda row: (-row[3], row[0]))
    out = Path(__file__).with_name("paladin-one-slot.json")
    out.write_text(json.dumps({"talents": talent_rows, "items": item_rows}, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, "items", len(items), "talents", len(TALENTS), flush=True)


if __name__ == "__main__":
    main()
