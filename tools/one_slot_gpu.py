"""One-slot screen on the exact OpenCL kernels: every item, talent and glyph alone on the bare hero.

    python3.11 tools/one_slot_gpu.py all                      every class, every level (about an hour and a half on two CPU cores)
    python3.11 tools/one_slot_gpu.py berserker --levels 15    one class at one level

For every spec, hero level 1..15 and 1..10 targets -> extract/one-slot/<hero>.json (the rows: what was worn) and
extract/one-slot/<hero>.npz (dps[level - 1, targets - 1, spec, row], whole numbers of a tenth of DPS). The top-N pools of the
runs (farm/top.py), the app's gains and the Google Sheet (tools/sheet_tables.py) are built from these files.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "tools")) if p not in sys.path]
OUT = ROOT / "extract" / "one-slot"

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
    # Feral Druid O00R (not the caster Druid)
    "feral_druid": dict(class_name="FeralDruid", module="farm.hybrid.feral_druid_cl", engine="FeralDruidCL",
                        specs=(("Primal", "primal"), ("Guardian", "guardian"), ("Savage", "savage")),
                        all_talents=True, bind=("I00D",)),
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
    # guide: without the items the class's guide leaves out
    "priest": dict(class_name="Priest", module="farm.hybrid.priest_cl", engine="PriestCL", all_talents=True, guide=True,
                   specs=(("Shadow", "shadow"), ("Discipline", "discipline"), ("Holy", "holy"))),
    "paladin": dict(class_name="Paladin", module="farm.hybrid.paladin_cl", engine="PaladinCL", all_talents=True, guide=True,
                    specs=(("Retribution", "retribution"), ("Protection", "protection"), ("Holy", "holy"))),
    "mage": dict(class_name="Mage", module="farm.hybrid.mage_cl", engine="MageCL", all_talents=True, guide=True,
                 specs=(("Frost", "frost"), ("Arcane", "arcane"), ("Fire", "fire"))),
}
LEVELS, MOST = 15, 10  # hero levels, targets


def rows_of(hero: str) -> tuple[list, dict]:
    """[kind, code, name, source] of every row, the bare hero first."""
    from sunken_sim.library import load_items
    from sunken_sim.search import GLYPHS, LEGENDARIES, ignored_item_names, pools_for

    cfg = HEROES[hero]
    mod = importlib.import_module(cfg["module"])
    shop, drop, legs = pools_for(load_items(), cfg["class_name"])
    shop_ids = {i.rawcode for i in shop}
    banned = ignored_item_names(cfg["class_name"]) if cfg.get("guide") else set()
    pool = {}
    for item in shop + drop + legs:
        if item.rawcode not in pool and item.name not in banned:
            pool[item.rawcode] = (item.name, "Legendary" if item.rawcode in LEGENDARIES else "Shop" if item.rawcode in shop_ids else "Drop")
    talents = sorted(((c, n) for c, n in mod.TALENT_NAMES.items() if cfg.get("all_talents") or c not in mod.IGNORED_TALENTS), key=lambda p: p[1])
    rows = [["bare", "", "", ""]] + [["item", c, n, s] for c, (n, s) in pool.items()] + [["talent", c, n, ""] for c, n in talents] \
        + [["glyph", c, n, ""] for c, n in sorted(GLYPHS.items(), key=lambda p: p[1])] \
        + [["combo", f"{t}+{i}", f"{dict(talents).get(t, t)} + {pool[i][0] if i in pool else i}", ""] for t, i in cfg.get("combos", ())]
    return rows, cfg


def measure(job: tuple[str, int]):
    """dps[targets - 1, spec, row] of one class at one level."""
    import numpy as np

    hero, level = job
    os.environ["FARM_LEVEL"] = str(level)
    from farm import runner as R
    from farm.hybrid import class_cl as C
    from sunken_sim.esc import ESC_ATTRS

    rows, cfg = rows_of(hero)
    mod = importlib.import_module(cfg["module"])
    space, items = C.full_space(hero, cfg["class_name"], mod.TALENT_NAMES)
    sources = R.source_map(items)
    wear = [([code] if kind == "item" else code.split("+")[1:] if kind == "combo" else [],
             [code] if kind == "talent" else code.split("+")[:1] if kind == "combo" else [],
             [code] if kind == "glyph" else []) for kind, code, _n, _s in rows]
    out = np.zeros((MOST, len(cfg["specs"]), len(rows)), dtype=np.int32)
    bound: dict = {}
    for k, (_title, spec) in enumerate(cfg["specs"]):
        for first, last in ((1, 8), (9, MOST)):  # the kernel's room for targets (class_cl.target_opts)
            e = getattr(mod, cfg["engine"])(space, items, sources, last, None, spec)
            args = ([e.picks_of(i) for i, _t, _g in wear], [e.talent_mask(x) for _i, x, _g in wear], [e.glyph_mask(g) for _i, _t, g in wear],
                    [[0] * len(ESC_ATTRS)] * len(wear))
            for targets in range(first, last + 1):
                e.targets = targets
                dps, _g, status = e.pick(*args)
                if status.any() or not (dps > 0).all():
                    raise SystemExit(f"{hero} {spec} level {level}, {targets} targets: kernel declined {int((status != 0).sum())} rows")
                out[targets - 1, k] = [round(round(float(d), 1) * 10) for d in dps]
            if first == 1 and level == LEVELS:
                e.targets = 5
                for code in cfg.get("bind", ()):  # the button a Diamond Ring binds to
                    if [code] in [i for i, _t, _g in wear]:
                        bound.setdefault(code, []).append(e.report([code])["bound_spell"] or "")
    return hero, level, out, bound


def main() -> None:
    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("heroes", nargs="+")
    ap.add_argument("--levels", default="", help="comma separated, default all")
    args = ap.parse_args()
    heroes = list(HEROES) if args.heroes == ["all"] else args.heroes
    levels = [int(x) for x in args.levels.split(",") if x] or list(range(LEVELS, 0, -1))
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for hero, level, got, bound in pool.map(measure, [(h, lv) for lv in levels for h in heroes]):
            rows, cfg = rows_of(hero)
            meta, numbers = OUT / f"{hero}.json", OUT / f"{hero}.npz"
            old = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() and numbers.exists() else {}
            same = [r[:2] for r in old.get("rows", [])] == [r[:2] for r in rows]
            dps = np.load(numbers)["dps"] if same else np.zeros((LEVELS, *got.shape), dtype=np.int32)
            dps[level - 1] = got
            new = {"titles": [t for t, _s in cfg["specs"]], "specs": [s for _t, s in cfg["specs"]], "bound": bound or old.get("bound", {}), "rows": rows}
            meta.write_text(json.dumps(new, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
            np.savez_compressed(numbers, dps=dps)
            print(hero, "level", level, "bare DPS at 1, 5, 10 targets", [(got[n, :, 0] / 10).tolist() for n in (0, 4, 9)], flush=True)


if __name__ == "__main__":
    main()
