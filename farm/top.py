"""Top-N items by one-slot DPS of one spec, plus Mind Amplifier, from extract/one-slot.

Every level and every number of targets has a table of its own, so a run against one target takes the items that deal most
to one target, a run against ten those that deal most to ten. Rows are ranked here by the spec's DPS.
Talents kept: those whose solo DPS beats the bare hero for that spec.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from farm.protocol import SPECS
from sunken_sim.esc import hero_level, pool_targets

EXTRACT = Path(__file__).resolve().parents[1] / "extract"
MIND_AMPLIFIER = "I0IC"
# The Forbidden Seal (shop) gives the fourth talent like the Mind Amplifier: its damage modes are always in the pool
# (attack speed, haste, Potency, Luck; user decision 2026-12-23)
SEALS = ("I06U", "I04G", "I04K", "I0A5")
RUNEMASTERY = "I0Q8"
TALENT_EXCLUDE = {"mage": {RUNEMASTERY}}
# Talents that only gain together with items (a lone-talent screen never shows them): always in the pool.
# Death Knight Blood Feast heals on every damage instance: damage through Bloodlord's Regalia and the
# health-dependent items (user decision 2026-11-27).
TALENT_INCLUDE = {"death_knight": {"I0CU"},
                  # Primal Instinct: the Feral Druid's forms count as summons (Savage, Guardian; user decision 2026-12-06)
                  ("feral_druid", "savage"): {"I0RS"}, ("feral_druid", "guardian"): {"I0RS"}}
# Items always added to the top-N pool (after it, like Mind Amplifier) so such talents meet their partners:
# Bloodlord's Regalia, Mask of the Blood Hungerer (Blood Feast as an item) and the items whose damage depends
# on the hero's health (Crimson Fury, Immortal Gladiator's Mask, The Furnace, Belt of Living Strength,
# Bloodhowl, Dark Iron Ale, Icecrown Ring).
ITEM_INCLUDE = {"death_knight": ("I05V", "I0NJ", "I024", "arsc", "I079", "fgun", "I05N", "I06J", "I015")}
# Primal Instinct's partners (Savage, Guardian): the summon items (Predaplant Thorn, Rexxar's Hunting Guise, Mark of the
# Wild, Tiger's Visage, Packleader's Talisman, Huntmaster's Sigil, Skyfeather Gloves) and the 15%+ Pet Damage items
# (Dinokeeper's Rod, Dinokeeper's Warmace, Witchcraft Relic)
_FERAL_PET = ("I05W", "I04A", "I06B", "schl", "I0GQ", "I0NL", "I0T2", "I0SV", "I0P2", "I0TY")
ITEM_INCLUDE.update({("feral_druid", "savage"): _FERAL_PET, ("feral_druid", "guardian"): _FERAL_PET})
# Glyphs added to the global glyph pool for one class / spec: Beastfury (summons +25% crit) for Primal Instinct
# and for the summons of the Death Knight, Druid, Mage, Shaman, Hunter, Necromancer, Siren, Tidewarrior,
# Tinker, Warlock and Witch Doctor (user decisions 2026-12-23; the Elemental Shaman has no attacking summon: the glyph changes nothing there)
GLYPH_INCLUDE = {key: {"I0OH": "Beastfury"} for key in (
    ("feral_druid", "savage"), ("feral_druid", "guardian"),
    ("death_knight", "frost"), ("death_knight", "blood"), ("death_knight", "unholy"),
    ("druid", "restoration"), ("druid", "balance"), ("mage", "frost"), ("mage", "arcane"), ("mage", "fire"),
    ("shaman", "restoration"), ("shaman", "enhancement"),
    ("hunter", "marksmanship"), ("hunter", "beast_mastery"), ("hunter", "survival"),
    ("necromancer", "bone"), ("necromancer", "blood"), ("necromancer", "essence"),
    ("siren", "sharpshooter"), ("siren", "watershaper"), ("siren", "seagrace"),
    ("tidewarrior", "myrmidon"), ("tidewarrior", "guardian"),
    ("tinker", "engineering"), ("tinker", "demolitions"), ("tinker", "nanotech"),
    ("warlock", "demonology"), ("warlock", "destruction"), ("warlock", "affliction"),
    ("witch_doctor", "voodoo"), ("witch_doctor", "poison"))}
SOURCE_POOL = {"Shop": "shop", "Drop": "drop", "Legendary": "legendary"}


def _key(text: str) -> str:
    return str(text).strip().lower().replace(" ", "_").replace("-", "_")


def _talent_names(hero: str) -> dict[str, str]:
    from farm.protocol import GPU_ONLY

    if hero in GPU_ONLY:
        import importlib

        return dict(importlib.import_module(f"farm.hybrid.{hero}_cl").TALENT_NAMES)
    if hero == "priest":
        from sunken_sim.search import TALENTS
    else:
        import importlib

        TALENTS = importlib.import_module(f"sunken_sim.{hero}").TALENTS
    return dict(TALENTS)


@lru_cache(maxsize=None)
def _screen(hero: str):
    """What tools/one_slot_gpu.py measured: the rows and dps[level - 1, targets - 1, spec, row] in tenths."""
    import numpy as np

    meta = json.loads((EXTRACT / "one-slot" / f"{hero}.json").read_text(encoding="utf-8"))
    if meta["specs"] != list(SPECS[hero]):
        raise RuntimeError(f"order of the specs in extract/one-slot/{hero}.json: {meta['specs']}")
    with np.load(EXTRACT / "one-slot" / f"{hero}.npz") as z:
        return meta, z["dps"]


@lru_cache(maxsize=256)
def table(hero: str, level: int = 15, targets: int = 5) -> dict:
    """One-slot DPS at a level against a number of targets: specs, bare[spec], items[{code,name,source,dps[]}],
    talents[{code,name,dps[]}], glyphs[...]."""
    meta, screen = _screen(hero)
    dps = [[v / 10 for v in row] for row in screen[level - 1, targets - 1].T.tolist()]
    if not dps[0][0]:
        raise RuntimeError(f"{hero}: level {level} is not measured (tools/one_slot_gpu.py)")
    rows: dict[str, list] = {"item": [], "talent": [], "glyph": [], "combo": []}
    for (kind, code, name, source), own in zip(meta["rows"][1:], dps[1:]):
        rows[kind].append({"code": code, "name": name, "source": source, "dps": own})
    return {"specs": meta["specs"], "bare": dps[0], "items": rows["item"], "talents": rows["talent"], "glyphs": rows["glyph"]}


def top_items(hero: str, spec: str, top: int, pool: str = "mixed", known: set[str] | None = None,
              level: int | None = None, targets: int | None = None) -> list[str]:
    """Codes of the top-N items by DPS for this spec, then the Forbidden Seals and Mind Amplifier if they are not among them."""
    data = table(hero, level or hero_level(), targets or pool_targets())
    i = data["specs"].index(spec)
    allowed = {"mixed": {"shop", "drop", "legendary"}, "shop": {"shop", "legendary"}, "drop": {"drop", "legendary"}}[pool]
    rows = [
        row
        for row in data["items"]
        if row["code"]
        and row["code"] != MIND_AMPLIFIER
        and SOURCE_POOL.get(row["source"], "drop") in allowed
        and (known is None or row["code"] in known)
    ]
    rows.sort(key=lambda row: (-row["dps"][i], row["code"]))
    codes: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if row["code"] in seen:
            continue
        seen.add(row["code"])
        codes.append(row["code"])
        if len(codes) >= top:
            break
    by_code = {row["code"]: row for row in rows}
    for code in (*ITEM_INCLUDE.get(hero, ()), *ITEM_INCLUDE.get((hero, spec), ())):
        if code in by_code and code not in seen:
            seen.add(code)
            codes.append(code)
    if pool != "drop":
        codes += [code for code in SEALS if code not in seen and (known is None or code in known)]
    codes.append(MIND_AMPLIFIER)
    return codes


def top_talents(hero: str, spec: str, level: int | None = None, targets: int | None = None) -> list[str]:
    data = table(hero, level or hero_level(), targets or pool_targets())
    i = data["specs"].index(spec)
    bare = float(data["bare"][i])
    names = _talent_names(hero)
    exclude = TALENT_EXCLUDE.get(hero, set())
    out = set()
    for row in data["talents"]:
        code = row["code"]
        if not code or code in exclude or code not in names:
            continue
        if row["dps"][i] > bare:
            out.add(code)
    include = set(TALENT_INCLUDE.get(hero, set())) | set(TALENT_INCLUDE.get((hero, spec), set()))
    out |= {code for code in include if code in names and code not in exclude}
    return sorted(out)
