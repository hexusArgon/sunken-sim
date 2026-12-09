"""One-slot Shaman screen: each talent alone, each allowed item in one slot, 5 targets.

Exact OpenCL kernel (farm/hybrid/shaman_cl.py; the Python model was removed 2026-12-08): same rows, rounding and
order as the Python screen it replaces.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from sunken_sim.library import load_items
from sunken_sim.search import GLYPHS, LEGENDARIES, pools_for
from sunken_sim.shadow import ORB_MODE

SPECS = (("Restoration", "restoration"), ("Enhancement", "enhancement"), ("Elemental", "elemental"))


def main() -> None:
    from farm import runner as R
    from farm.hybrid import class_cl as C, shaman_cl as M
    from sunken_sim.esc import ESC_ATTRS

    TALENTS = M.TALENT_NAMES
    shop, drop, legs = pools_for(load_items(), "Shaman")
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

    space, by_code = C.full_space("shaman", "Shaman", TALENTS)
    engines = {spec: M.ShamanCL(space, by_code, R.source_map(by_code), 5, None, spec) for _t, spec in SPECS}
    zero = [0] * len(ESC_ATTRS)
    glyphs = sorted(GLYPHS.items(), key=lambda pair: pair[1])

    def run(builds):
        """[(codes, talents, glyphs)] -> per spec title the DPS of every build"""
        out = {}
        for title, spec in SPECS:
            e = engines[spec]
            dps, _g, status = e.pick([e.picks_of(c) for c, _t, _g2 in builds], [e.talent_mask(t) for _c, t, _g2 in builds],
                                     [e.glyph_mask(g) for _c, _t, g in builds], [zero] * len(builds))
            if status.any():
                raise SystemExit(f"shaman {spec}: kernel declined {int((status != 0).sum())} one-slot rows")
            out[title] = [float(d) for d in dps]
        return out

    talents = sorted(TALENTS.items(), key=lambda pair: pair[1])
    builds = ([((), (), ())] + [((), (code,), ()) for code, _n in talents] + [((code,), (), ()) for _l, code, _s, _i in items]
              + [((), (), (code,)) for code, _n in glyphs])
    dps = run(builds)
    bare = {title: round(dps[title][0], 1) for title, _spec in SPECS}
    talent_rows = [["Талант", "Restoration DPS", "Enhancement DPS", "Elemental DPS"]]
    talent_rows.append(["Без таланта", bare["Restoration"], bare["Enhancement"], bare["Elemental"]])
    for k, (code, name) in enumerate(talents):
        row = [name] + [round(dps[title][1 + k], 1) for title, _spec in SPECS]
        talent_rows.append(row)
    item_rows = [[
        "Предмет",
        "Код",
        "Источник",
        "Restoration DPS",
        "Enhancement DPS",
        "Elemental DPS",
        "Привязка Restoration",
        "Привязка Enhancement",
        "Привязка Elemental",
    ]]
    item_rows.append(["Без предмета", "", "", bare["Restoration"], bare["Enhancement"], bare["Elemental"], "", "", ""])
    for k, (label, rawcode, source, _item) in enumerate(items):
        j = 1 + len(talents) + k
        # the Diamond Ring binding: the report's best button (no ring: none)
        bindings = [(engines[spec].report((rawcode,))["bound_spell"] or "") if rawcode == "I00D" else ""
                    for _title, spec in SPECS]
        item_rows.append([label, rawcode, source] + [round(dps[title][j], 1) for title, _spec in SPECS] + bindings)
    item_rows[2:] = sorted(item_rows[2:], key=lambda row: (-row[4], row[0]))
    glyph_rows = [["Глиф", "Код", "Restoration DPS", "Enhancement DPS", "Elemental DPS"]]
    glyph_rows.append(["Без глифа", "", bare["Restoration"], bare["Enhancement"], bare["Elemental"]])
    for k, (code, name) in enumerate(glyphs):
        j = 1 + len(talents) + len(items) + k
        glyph_rows.append([name, code] + [round(dps[title][j], 1) for title, _spec in SPECS])
    out = Path(__file__).with_name("shaman-one-slot.json")
    payload = {"talents": talent_rows, "items": item_rows, "glyphs": glyph_rows}
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, "items", len(items), "talents", len(TALENTS), "glyphs", len(GLYPHS), flush=True)


if __name__ == "__main__":
    main()
