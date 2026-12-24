"""One-slot screen on the exact OpenCL kernels (no Python fight model).

    python3.11 tools/one_slot_gpu.py berserker
    python3.11 tools/one_slot_gpu.py all

Each talent, each item of the class pools, each glyph alone on the bare hero, 5 targets,
for every spec -> extract/<hero>-one-slot.json; Priest, Paladin and Mage -> their blocks of extract/one-slot-classes.json.
The top-N pools of the runs (farm/top.py) and the Google Sheet (tools/sheet_tables.py) are built from these files.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

HEROES = {
    "berserker": dict(class_name="Berserker", module="farm.hybrid.berserker_cl", engine="BerserkerCL",
                      specs=(("Headhunter", "headhunter"), ("Poison", "poison"), ("Fury", "fury"))),
    "demon_hunter": dict(class_name="DemonHunter", module="farm.hybrid.demon_hunter_cl", engine="DemonHunterCL",
                         specs=(("Havoc", "havoc"), ("Vengeance", "vengeance"), ("Devourer", "devourer"))),
    "dragon_sentinel": dict(class_name="DragonSentinel", module="farm.hybrid.dragon_sentinel_cl",
                            engine="DragonSentinelCL",
                            specs=(("Ruby", "ruby"), ("Obsidian", "obsidian"), ("Emerald", "emerald"))),
    # the caster Druid (E009); Feral Druid is another class. Every talent row is kept (the old screen did),
    # Diamond Ring rows name the binding the fight chose.
    "druid": dict(class_name="Druid", module="farm.hybrid.druid_cl", engine="DruidCL",
                  specs=(("Restoration", "restoration"), ("Balance", "balance")), all_talents=True, bind=("I00D",)),
    # Feral Druid O00R (not the caster Druid); its sheet file keeps the old name
    "feral_druid": dict(class_name="FeralDruid", module="farm.hybrid.feral_druid_cl", engine="FeralDruidCL",
                        specs=(("Primal", "primal"), ("Guardian", "guardian"), ("Savage", "savage")),
                        all_talents=True, bind=("I00D",), out="feral-druid-one-slot.json"),
    "hunter": dict(class_name="Hunter", module="farm.hybrid.hunter_cl", engine="HunterCL",
                   specs=(("Marksmanship", "marksmanship"), ("Beast Mastery", "beast_mastery"), ("Survival", "survival"))),
    "monk": dict(class_name="Monk", module="farm.hybrid.monk_cl", engine="MonkCL",
                 specs=(("Windwalker", "windwalker"), ("Brewmaster", "brewmaster"), ("Mistweaver", "mistweaver"))),
    "necromancer": dict(class_name="Necromancer", module="farm.hybrid.necromancer_cl", engine="NecromancerCL",
                        specs=(("Bone", "bone"), ("Blood", "blood"), ("Essence", "essence"))),
    "warrior": dict(class_name="Warrior", module="farm.hybrid.warrior_cl", engine="WarriorCL",
                    specs=(("Protection", "protection"), ("Arms", "arms"), ("Fury", "fury"))),
    "rogue": dict(class_name="Rogue", module="farm.hybrid.rogue_cl", engine="RogueCL",
                  specs=(("Subtlety", "subtlety"), ("Combat", "combat"))),
    "siren": dict(class_name="Siren", module="farm.hybrid.siren_cl", engine="SirenCL",
                  specs=(("Sharpshooter", "sharpshooter"), ("Watershaper", "watershaper"), ("Seagrace", "seagrace"))),
    "tidewarrior": dict(class_name="Tidewarrior", module="farm.hybrid.tidewarrior_cl", engine="TidewarriorCL",
                        specs=(("Myrmidon", "myrmidon"), ("Guardian", "guardian"))),
    "tinker": dict(class_name="Tinker", module="farm.hybrid.tinker_cl", engine="TinkerCL",
                   specs=(("Engineering", "engineering"), ("Demolitions", "demolitions"), ("Nanotech", "nanotech"))),
    "warlock": dict(class_name="Warlock", module="farm.hybrid.warlock_cl", engine="WarlockCL",
                    specs=(("Demonology", "demonology"), ("Destruction", "destruction"), ("Affliction", "affliction"))),
    "windmaster": dict(class_name="Windmaster", module="farm.hybrid.windmaster_cl", engine="WindmasterCL",
                       specs=(("Upheaval", "upheaval"), ("Storm", "storm"), ("Combat", "combat"))),
    "witch_doctor": dict(class_name="WitchDoctor", module="farm.hybrid.witch_doctor_cl", engine="WitchDoctorCL",
                         specs=(("Voodoo", "voodoo"), ("Poison", "poison"))),
    "death_knight": dict(class_name="DeathKnight", module="farm.hybrid.death_knight_cl", engine="DeathKnightCL",
                         specs=(("Frost", "frost"), ("Blood", "blood"), ("Unholy", "unholy")),
                         # Blood Feast gains only with its partners (farm.top.TALENT_INCLUDE / ITEM_INCLUDE)
                         combos=[("I0CU", code) for code in ("I05V", "I024", "arsc", "I079", "fgun", "I05N", "I06J",
                                                             "I015")]),
    "shaman": dict(class_name="Shaman", module="farm.hybrid.shaman_cl", engine="ShamanCL",
                   specs=(("Restoration", "restoration"), ("Enhancement", "enhancement"), ("Elemental", "elemental")),
                   all_talents=True, bind=("I00D",)),
    # block: the class's part of one-slot-classes.json, without the items its guide leaves out
    "priest": dict(class_name="Priest", module="farm.hybrid.priest_cl", engine="PriestCL", all_talents=True, block="Priest",
                   specs=(("Shadow", "shadow"), ("Discipline", "discipline"), ("Holy", "holy"))),
    "paladin": dict(class_name="Paladin", module="farm.hybrid.paladin_cl", engine="PaladinCL", all_talents=True, block="Paladin",
                    specs=(("Retribution", "retribution"), ("Protection", "protection"), ("Holy", "holy"))),
    "mage": dict(class_name="Mage", module="farm.hybrid.mage_cl", engine="MageCL", all_talents=True, block="Mage",
                 specs=(("Frost", "frost"), ("Arcane", "arcane"), ("Fire", "fire"))),
}
TARGETS = 5


def main() -> None:
    for hero in HEROES if sys.argv[1] == "all" else sys.argv[1:]:
        measure(hero)


def write_block(cfg: dict, titles, bare, pool, talents, glyphs, value) -> None:
    """The layout of one-slot-classes.json."""
    from sunken_sim.library import load_items

    tips = {i.rawcode: i.tip for i in load_items()}
    dps = lambda case: [value[t][case] for t in titles]  # noqa: E731
    order = lambda row: (-row["dps"][0], row["name"])  # noqa: E731
    out = Path("extract") / "one-slot-classes.json"
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    data[cfg["block"]] = {
        "specs": titles, "bare": [bare[t] for t in titles],
        "items": sorted(({"name": label, "tip": tips.get(c, ""), "code": c, "source": src, "dps": dps(((c,), (), ()))}
                         for c, (label, src) in pool.items()), key=order),
        "talents": sorted(({"name": n, "tip": tips.get(c, ""), "dps": dps(((), (c,), ()))} for c, n in talents), key=order),
        "glyphs": sorted(({"name": n, "tip": tips.get(c, ""), "dps": dps(((), (), (c,)))} for c, n in glyphs), key=order)}
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, cfg["block"], "items", len(pool), "talents", len(talents), "glyphs", len(glyphs), "bare", bare)


def measure(hero: str) -> None:
    from farm import runner as R
    from farm.hybrid import class_cl as C
    from sunken_sim.esc import ESC_ATTRS
    from sunken_sim.search import GLYPHS, LEGENDARIES, ignored_item_names, pools_for
    from sunken_sim.library import load_items
    from sunken_sim.shadow import ORB_MODE

    cfg = HEROES[hero]
    mod = importlib.import_module(cfg["module"])
    space, items = C.full_space(hero, cfg["class_name"], mod.TALENT_NAMES)
    sources = R.source_map(items)
    shop, drop, legs = pools_for(load_items(), cfg["class_name"])
    shop_ids = {i.rawcode for i in shop}
    pool = {}
    banned = ignored_item_names(cfg["class_name"]) if cfg.get("block") else set()
    for item in shop + drop + legs:
        if item.rawcode in pool or item.name in banned:
            continue
        label = f"{item.name} ({ORB_MODE[item.rawcode]})" if item.rawcode in ORB_MODE else item.name
        src = "Legendary" if item.rawcode in LEGENDARIES else "Shop" if item.rawcode in shop_ids else "Drop"
        pool[item.rawcode] = (label, src)
    talents = sorted(((c, n) for c, n in mod.TALENT_NAMES.items()
                      if cfg.get("all_talents") or c not in mod.IGNORED_TALENTS), key=lambda p: p[1])
    glyphs = sorted(GLYPHS.items(), key=lambda p: p[1])
    titles = [t for t, _ in cfg["specs"]]
    zero = [0] * len(ESC_ATTRS)

    cases = [((), (), ())] + [((), (c,), ()) for c, _ in talents] + [((code,), (), ()) for code in pool] + \
            [((), (), (c,)) for c, _ in glyphs]
    combos = [((item,), (talent,), ()) for talent, item in cfg.get("combos", ())]
    cases += combos
    value = {}
    bound = {}
    for title, spec in cfg["specs"]:
        engine = getattr(mod, cfg["engine"])(space, items, sources, TARGETS, None, spec)
        dps, _g, status = engine.pick([engine.picks_of(i) for i, _t, _gl in cases],
                                      [engine.talent_mask(t) for _i, t, _gl in cases],
                                      [engine.glyph_mask(gl) for _i, _t, gl in cases], [zero] * len(cases))
        if status.any():
            raise SystemExit(f"{spec}: kernel declined {int((status != 0).sum())} rows")
        value[title] = {case: round(float(d), 1) for case, d in zip(cases, dps)}
        for code in cfg.get("bind", ()):
            if code in pool:
                bound[(title, code)] = engine.report([code])["bound_spell"] or ""
    bare = {t: value[t][((), (), ())] for t in titles}
    if not all(v > 0 for v in bare.values()):
        raise SystemExit(f"bare DPS is not positive: {bare}")

    if cfg.get("block"):
        write_block(cfg, titles, bare, pool, talents, glyphs, value)
        return
    talent_rows = [["Талант", "Код"] + [f"{t} DPS" for t in titles], ["Без таланта", ""] + [bare[t] for t in titles]]
    talent_rows += [[n, c] + [value[t][((), (c,), ())] for t in titles] for c, n in talents]
    item_rows = [["Предмет", "Код", "Источник"] + [f"{t} DPS" for t in titles] + [f"Привязка {t}" for t in titles],
                 ["Без предмета", "", ""] + [bare[t] for t in titles] + [""] * len(titles)]
    body = [[label, code, src] + [value[t][((code,), (), ())] for t in titles] + [bound.get((t, code), "") for t in titles]
            for code, (label, src) in pool.items()]
    body.sort(key=lambda row: (-max(row[3:3 + len(titles)]), row[0]))
    item_rows += body
    glyph_rows = [["Глиф", "Код"] + [f"{t} DPS" for t in titles], ["Без глифа", ""] + [bare[t] for t in titles]]
    glyph_rows += [[n, c] + [value[t][((), (), (c,))] for t in titles] for c, n in glyphs]
    payload = {"specs": titles, "talents": talent_rows, "items": item_rows, "glyphs": glyph_rows}
    if combos:
        # talent + item together: DPS, and the talent's gain over the item alone
        tname = dict(talents)
        combo_rows = [["Талант + предмет", "Коды"] + [f"{t} DPS" for t in titles] + [f"Прирост таланта {t}" for t in titles]]
        for case in combos:
            (item,), (talent,), _ = case
            label = f"{tname.get(talent, talent)} + {pool[item][0] if item in pool else item}"
            alone = ((item,), (), ())
            combo_rows.append([label, f"{talent}+{item}"] + [value[t][case] for t in titles]
                              + [round(value[t][case] - value[t][alone], 1) for t in titles])
        payload["combos"] = combo_rows
    out = Path("extract") / cfg.get("out", f"{hero}-one-slot.json")
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, "items", len(pool), "talents", len(talents), "glyphs", len(glyphs), "bare", bare)


if __name__ == "__main__":
    main()
