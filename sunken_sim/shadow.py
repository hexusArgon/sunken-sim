"""Shadow Priest single-target simulator for Sunken City, level 15.

The fight is 30 seconds against one target that stays at full health and has no
armor. Damage is the expected value of crits and procs, so the search is stable.
"""

from __future__ import annotations

import heapq
import itertools
import math
import re
from dataclasses import dataclass
from pathlib import Path

from sunken_sim.library import Item, load_items
from sunken_sim.stacking import allows_copies, stack_fields

FIGHT = 30.0
CAST_POINT = 0.15
CAST_BACKSWING = 0.30
LEVEL = 15
DUMMY_ARMOR = 15.0
ARMOR_FACTOR = 0.04
SWP_SLOTS = 8  # SW:P expiry points kept per target (Cosmic Horrors); see simulate
CHAOS_UNARMORED = 1.25
# Median max health of custom monsters that have explicit armor and an attack,
# excluding locusts, invulnerable units, and hero inventories.
MEDIAN_MONSTER_HP = 5300.0
ORB_MODE = {"I07O": "Fire", "I0NS": "Frost", "I0NT": "Shadow"}
SULFURAS = "I0BR"

# Added to the type bonus before Insanity multiplies the magical bonus.
# Values are the map's MagicalType_Bonus / PhysicalType_Bonus adds.
MAGICAL_ADDS = {
    "I0AV": 0.18,
    "I0BL": 0.14,
    "ofr2": 0.15,
    "I0FU": 0.12,
    "I030": 0.08,
    "fgdg": 0.10,
    "tgrh": 0.20,
    "I07F": 0.13,
    "I0NI": 0.12,
    "fgrd": 0.30,
    "oflg": 0.08,
    "rde0": 0.05,
    "I048": 0.20,
    "I00Q": 0.05,
    "I04J": 0.10,
    "I0JO": 0.30,
}
PHYSICAL_ADDS = {
    "I0AV": 0.18,
    "I0BL": 0.14,
    "ofr2": 0.15,
    "I0AL": 0.10,
    "I017": 0.12,
    "I07K": 0.13,
    "tgrh": 0.20,
    "I0GM": 0.05,
    "I044": 0.18,
    "I055": 0.18,
}

# O009 grown with int(base + (level - 1) * per level), matching Warcraft truncation.
BASE_STR = int(3 + (LEVEL - 1) * 1.5)
BASE_AGI = int(8 + (LEVEL - 1) * 0.8)
BASE_INT = int(27 + (LEVEL - 1) * 2.7)
SKILL_POINTS = 30  # ESC total from user; map cap 20 per attr (udg_ESC_Points_Cap)
MIND_AMPLIFIER = "I0IC"
# The Forbidden Seal: one shop item, its Use switches the bonus stat (each mode is an item of its own): none, attack speed,
# armour, haste, Potency, Luck. HasForbiddenSeal: any of them or the Mind Amplifier = the fourth talent, at most one more.
SEALS = ("I056", "I06U", "I04B", "I04G", "I04K", "I0A5")
TALENT_SLOT_ITEMS = frozenset((MIND_AMPLIFIER, *SEALS))

TALENTS = {
    "I0KF": "Dark Torment",
    "I0HL": "Psychic Link",
    "I0PU": "Insanity",
    "I0PS": "Catharsis",
    "I0HP": "Cosmic Horrors",
    "I0SA": "Clairvoyance",
    "I0SB": "Answered Prayers",
    "I0SC": "Touch of the Naaru",
}
GLYPHS = {
    "I07B": "Fortitude",
    "I0JA": "Glass Cannon",
    "I0AV": "Unsealed Power",
    "I0OF": "Mindhaste",
    "I0H3": "Hellfire",
    "I0EK": "Supremacy",
    "I0HC": "Animosity",
    "I0H5": "Thunder",
}


@dataclass(frozen=True)
class Build:
    talents: frozenset[str]
    glyphs: frozenset[str]
    items: tuple[Item, ...]
    potency_points: int
    mastery_points: int
    crit_points: int = 0
    luck_points: int = 0
    haste_points: int = 0
    attack_speed_points: int = 0
    damage_points: int = 0
    health_points: int = 0
    mana_points: int = 0
    healing_power_points: int = 0
    pet_damage_points: int = 0


@dataclass
class Report:
    build: Build
    dps: float
    total: float
    sources: dict[str, float]
    actions: list[tuple[float, str]]
    stats: dict[str, float]
    targets: int = 1
    orb_mode: str | None = None
    bound_spell: str | None = None
    mana_left: float = 100.0


def _has(build: Build, rawcode: str) -> bool:
    return rawcode in build.talents or rawcode in build.glyphs


def _wears(build: Build, rawcode: str) -> bool:
    return _has(build, rawcode) or any(item.rawcode == rawcode for item in build.items)


def _copy_value(rawcode: str, field: str, tooltip: float, first: bool) -> float:
    if first:
        return tooltip
    bonus = stack_fields(rawcode)
    if field not in bonus:
        return 0.0
    return bonus[field]


# Percent added to the base mana regen (1.20 + 0.10×intellect), once per item type.
_MANA_REGEN_RATE = {
    "sbch": 0.20,
    "pmna": 0.15,
    "anfg": 0.15,
    "tmmt": 0.15,
    "I0GH": 0.55,
    "I0CL": 0.40,
    "I0E5": 0.15,
    "I05F": 0.25,
    "I0G0": 0.30,
    "I02V": 0.20,
    "I0CF": 0.30,
    "I0G1": 0.20,
    "I0AJ": 0.70,
    "I0AC": 0.70,
    "I0J3": 0.95,
    "I0J7": 0.40,
    "I08E": 0.30,
}
# Fraction of maximum mana added to the same per-second stat, once per item type.
_MANA_MAX_FRACTION = {
    "I04U": 0.003,
    "I0D8": 0.004,
    "I0T2": 0.004,
    "I05E": 0.01,
    "I009": 0.01,
    "I0SM": 0.004,
    "I08L": 0.005,
    "I06S": 0.004,
}
_MP5 = re.compile(r"(\d+(?:[.,]\d+)?)\s+mana per 5 seconds", re.I)
_REFUND_PCT = re.compile(r"spellcasts refund (\d+(?:[.,]\d+)?)% of their mana cost", re.I)
_REFUND_CHANCE = re.compile(
    r"(\d+(?:[.,]\d+)?)% chance to refund (\d+(?:[.,]\d+)?)% of their mana cost",
    re.I,
)
_REFUND_FLAT = re.compile(r"spellcasts to refund (\d+(?:[.,]\d+)?) mana\b", re.I)
_REFUND_MASTERY = re.compile(
    r"spellcasts refund mana equal to (\d+(?:[.,]\d+)?)% of your Mastery",
    re.I,
)
_MAX_MANA_SEC = re.compile(
    r"Restores mana equal to (\d+(?:[.,]\d+)?)% of your maximum mana each second",
    re.I,
)
_ATTACK_MANA = re.compile(
    r"attacks restore (\d+(?:[.,]\d+)?) [Mm]ana(?:, plus additional amount equal to | plus additional )(\d+(?:[.,]\d+)?)% of maximum [Mm]ana",
)
# Flat-only form: "Equip: Your attacks restore 2 mana." (Spectral Dagger).
_ATTACK_MANA_FLAT = re.compile(r"attacks restore (\d+(?:[.,]\d+)?) [Mm]ana\.")
_DAMAGE_MANA = re.compile(
    r"Dealing damage from any source causes your hero to restore (\d+(?:[.,]\d+)?)% of maximum mana",
    re.I,
)


def _tip_number(text: str) -> float:
    return float(text.replace(",", "."))


def _passive_mana(items: tuple) -> dict[str, float]:
    """Mana the hero gets back from item passives. A second copy does not repeat it.

    Percent refunds multiply the mana cost the way the map does: two 15% refunds
    leave 85% × 85% of the cost, and the hero is given back the rest.
    """
    keep = 1.0
    flat = 0.0
    mastery = 0.0
    per_second = 0.0
    attack = 0.0
    attack_pct = 0.0
    attack_crit = 0.0
    damage_pct = 0.0
    seen: set[str] = set()
    for item in items:
        if item.rawcode in seen:
            continue
        seen.add(item.rawcode)
        tip = item.tip
        for raw in _REFUND_PCT.findall(tip):
            keep *= 1.0 - _tip_number(raw) / 100.0
        for chance, part in _REFUND_CHANCE.findall(tip):
            keep *= 1.0 - (_tip_number(chance) / 100.0) * (_tip_number(part) / 100.0)
        for raw in _REFUND_FLAT.findall(tip):
            flat += _tip_number(raw)
        for raw in _REFUND_MASTERY.findall(tip):
            mastery += _tip_number(raw) / 100.0
        if _MAX_MANA_SEC.search(tip):
            for raw in _MAX_MANA_SEC.findall(tip):
                per_second += _tip_number(raw) / 100.0
        elif item.rawcode in _MANA_MAX_FRACTION:
            per_second += _MANA_MAX_FRACTION[item.rawcode]
        for raw_flat, raw_pct in _ATTACK_MANA.findall(tip):
            attack += _tip_number(raw_flat)
            attack_pct += _tip_number(raw_pct) / 100.0
        for raw_flat in _ATTACK_MANA_FLAT.findall(tip):
            attack += _tip_number(raw_flat)
        if "doubled for Critical Strikes" in tip and _ATTACK_MANA.search(tip):
            attack_crit = 1.0
        for raw in _DAMAGE_MANA.findall(tip):
            damage_pct += _tip_number(raw) / 100.0
    return {
        "cast_refund": 1.0 - keep,
        "cast_refund_flat": flat,
        "cast_refund_mastery": mastery,
        "mana_per_second": per_second,
        "attack_mana": attack,
        "attack_mana_pct": attack_pct,
        "attack_mana_crit": attack_crit,
        "damage_mana_pct": damage_pct,
    }


def cast_mana_back(cost: float, stats: dict) -> float:
    return (
        cost * stats["cast_refund"]
        + stats["cast_refund_flat"]
        + stats["cast_refund_mastery"] * stats["mastery"]
    )


def attack_mana_gain(stats: dict) -> float:
    gain = stats["attack_mana"] + stats["attack_mana_pct"] * stats["mana_max"]
    if stats["attack_mana_crit"]:
        gain *= 1.0 + min(stats["crit"], 100.0) / 100.0
    return gain


def _mana_regen(build: Build, intel: float, mana_max: float, items: tuple, _mana_passives=None) -> float:
    """Mana gained per second while below maximum.

    The map adds (1.20 + 0.10×intellect) plus item bonuses, then every 0.25 s
    applies 20% of that stat. Four ticks are 80% of the stat per second.
    """
    rate = 0.0
    mp5 = 0.0
    seen: set[str] = set()
    for item in items:
        if item.rawcode in seen:
            continue
        seen.add(item.rawcode)
        rate += _MANA_REGEN_RATE.get(item.rawcode, 0.0)
        for match in _MP5.findall(item.tip):
            mp5 += float(match.replace(",", "."))
    passive = _passive_mana(items) if _mana_passives is None else _mana_passives
    stat = (1.20 + 0.10 * intel) * (1.0 + rate)
    stat += mp5 / 5.0
    stat += passive["mana_per_second"] * mana_max
    if _has(build, "I0H0"):
        stat += 1.50 + 0.0075 * mana_max
    return stat * 0.80


def character(
    build: Build,
    base_str: int | None = None,
    base_agi: int | None = None,
    base_int: int | None = None,
    white_base: float = 10.0,
    bake_timed_buffs: bool = True,
    _mana_passives=None,
    primary: str = "int",
) -> dict[str, float]:
    """primary: the hero's main attribute ("int" or "agi"); item primary-attribute bonuses and the
    Fortitude glyph go there (before 2026-11-14 always intellect, wrong for the Feral Druid)."""
    if primary not in ("int", "agi"):
        raise ValueError(primary)
    intel = BASE_INT if base_int is None else base_int
    strength = BASE_STR if base_str is None else base_str
    agility = BASE_AGI if base_agi is None else base_agi
    potency = 0.5 * build.potency_points
    mastery = build.mastery_points
    damage = 2.0 * build.damage_points  # ESC Attack Damage +2 via tech R002
    mana = 20.0 * build.mana_points  # ESC Mana +20 via tech R000
    crit = build.crit_points
    rating = 0.0
    haste = 0.01 * build.haste_points  # ESC Haste +1%
    attack_speed = 0.02 * build.attack_speed_points  # ESC Attack Speed +2%
    seen: set[str] = set()
    for item in build.items:
        first = item.rawcode not in seen
        seen.add(item.rawcode)
        bonus = stack_fields(item.rawcode)
        intel += _copy_value(item.rawcode, "intel", item.intel, first)
        intel += _copy_value(item.rawcode, "all_stats", item.all_stats, first)
        strength += _copy_value(item.rawcode, "strength", item.strength, first)
        strength += _copy_value(item.rawcode, "all_stats", item.all_stats, first)
        agility += _copy_value(item.rawcode, "agility", item.agility, first)
        agility += _copy_value(item.rawcode, "all_stats", item.all_stats, first)
        if primary == "int":
            if first and bonus.get("primary") and not item.intel and not item.all_stats:
                intel += bonus["primary"]
            elif not first:
                intel += bonus.get("primary", 0)
        else:
            if first and bonus.get("primary") and not item.agility and not item.all_stats:
                agility += bonus["primary"]
            elif not first:
                agility += bonus.get("primary", 0)
        potency += _copy_value(item.rawcode, "potency", item.potency, first)
        mastery += _copy_value(item.rawcode, "mastery", item.mastery, first)
        damage += _copy_value(item.rawcode, "damage", item.damage, first)
        mana += item.mana if first else 0
        crit += _copy_value(item.rawcode, "crit", item.crit, first)
        rating += _copy_value(item.rawcode, "crit_rating", item.crit_rating, first)
        if item.rawcode == "I06M":
            if first:
                haste += 0.075
        else:
            haste += _copy_value(item.rawcode, "haste", item.haste, first) / 100
        attack_speed += _copy_value(item.rawcode, "attack_speed", item.attack_speed, first) / 100
    if _has(build, "I07B"):
        if primary == "int":
            intel += 4 + 2 * LEVEL
        else:
            agility += 4 + 2 * LEVEL
    if _has(build, "I0EK"):
        mastery += 20
    damage = white_base + 0.75 * intel + damage
    mana = 175 + 7 * intel + mana
    if _has(build, "I0SA"):
        crit += 8
    if _has(build, "I0HC"):
        crit += 12
        rating += 0.15
    if _has(build, "I0OF"):
        haste += 0.07
    agility_speed = min(1.0, 0.004 * agility)
    attack_speed = max(-0.8, min(4.0, attack_speed + agility_speed))
    attack_base = 2.0 * (1.20 if any(item.rawcode == "I0JO" for item in build.items) else 1.0)
    if bake_timed_buffs and _has(build, "I0GZ"):
        # Battle Frenzy: 18% x Luck per attack while it is off, 5 s (renewal uptime on the unbuffed swing).
        unbuffed_swing = attack_base / (1 + attack_speed)
        frenzy_chance = min(1.0, 0.18 * (1.0 + sheet_luck(build)))
        uptime = 5.0 / (5.0 + unbuffed_swing / frenzy_chance)
        attack_speed = max(-0.8, min(4.0, attack_speed + 0.32 * uptime))
    spell_crit = any(item.spell_crit for item in build.items)
    spell_mult = 1.65 if any(item.spell_crit and "65%" in item.tip for item in build.items) else 1.50
    flat_cdr = 0.0
    if _has(build, "I0OF"):
        flat_cdr += 0.20
    if _wears(build, "I096"):
        flat_cdr += 0.50
    if _wears(build, "I03C"):
        flat_cdr += 0.50
    if _wears(build, "I00L"):
        flat_cdr += 1.50
    if _wears(build, "I00Y"):
        flat_cdr -= 1.00
    cd_temp = 1.0
    if _wears(build, "I07P"):
        cd_temp *= 0.92
    if _wears(build, "I048"):
        cd_temp *= 0.87
    cd_increase = 1.0
    cd_increase += 0.12 * sum(item.rawcode == "I0FW" for item in build.items)
    cd_increase += 0.10 * sum(item.rawcode == "I0QT" for item in build.items)
    cd_temp *= cd_increase
    crit_as = 0.0
    crit_as_duration = 0.0
    stab_chance = 0.0
    stab_ratio = 0.0
    auto_pct = 1.0
    executes = []
    stun_per_swing = 0.0
    cast_stun_lock = 0.0
    double_attack_potency = False
    armor_pen = 0.0
    once: set[str] = set()
    for item in build.items:
        if item.rawcode in once:
            continue
        once.add(item.rawcode)
        stun_per_swing += item.stun_chance * item.stun_duration
        if item.cast_stun_chance and item.cast_stun_duration > 0:
            cast_stun_lock += item.cast_stun_chance * item.cast_stun_duration
        double_attack_potency = double_attack_potency or item.double_attack_potency
        if item.rawcode not in ("I07O", "I0NS"):
            armor_pen += item.armor_pen
        crit_as += item.crit_as
        if item.crit_as:
            # Only crit -> attack speed items: other tooltips also say "Attack Speed for N seconds"
            # (I02T: 8 s); before 2026-11-12 any of them set the duration.
            crit_as_duration = max(crit_as_duration, item.crit_as_duration)
        stab_chance += item.stab_chance
        stab_ratio = max(stab_ratio, item.stab_ratio)
        auto_pct += item.auto_pct
        if item.execute_pct > 0:
            executes.append((item.execute_below, item.execute_pct))
    soul_rate = 0.003 if _wears(build, "I03L") else 0.0
    if bake_timed_buffs and crit_as > 0 and crit > 0 and crit_as_duration > 0:
        base_speed = attack_speed
        for _ in range(2):
            swing = attack_base / (1 + attack_speed)
            rate = min(crit, 100.0) / 100.0 / swing
            uptime = 1.0 - math.exp(-rate * crit_as_duration)
            attack_speed = max(-0.8, min(4.0, base_speed + crit_as * uptime))
    luck = sheet_luck(build)  # before 2026-11-12: ESC points only (no item luck, no Fortune)
    pet_damage = 0.015 * getattr(build, "pet_damage_points", 0)
    healing_power = float(getattr(build, "healing_power_points", 0) or 0)
    return {
        "int": intel,
        "str": strength,
        "agi": agility,
        "potency": potency,
        "mastery": mastery,
        "ad": damage,
        "mana_max": mana,
        "crit": min(100.0, crit),
        "rating": rating,
        "haste": haste,
        "attack_speed": attack_speed,
        "pet_damage": pet_damage,
        "healing_power": healing_power,
        "health_points": int(getattr(build, "health_points", 0) or 0),
        "frenzy": 1.0 if _has(build, "I0GZ") else 0.0,
        "crit_as": crit_as,
        "crit_as_duration": crit_as_duration,
        "spell_crit": float(spell_crit),
        "spell_mult": spell_mult,
        "flat_cdr": flat_cdr,
        "cd_temp": cd_temp,
        "stun_per_swing": stun_per_swing,
        "cast_stun_lock": cast_stun_lock,
        "attack_potency": 2.0 if double_attack_potency else 1.0,
        "auto_pct": auto_pct,
        "executes": executes,
        "armor_pen": armor_pen,
        "soul_rate": soul_rate,
        "stab_chance": stab_chance,
        "stab_ratio": stab_ratio,
        "luck": luck,
        "swp_period": 1 / (1 + haste),
        "attack_base": attack_base,
        "swing": attack_base / (1 + attack_speed),
        "mana_regen": _mana_regen(build, intel, mana, build.items, _mana_passives),
        **{key: value for key, value in (_passive_mana(build.items) if _mana_passives is None else _mana_passives).items() if key != "mana_per_second"},
    }


def target_hp(time: float) -> float:
    return max(0.0, 1.0 - time / FIGHT)


def _execute_factor(stats: dict, time: float) -> float:
    hp = target_hp(time)
    factor = 1.0
    for threshold, bonus in stats["executes"]:
        if hp <= threshold:
            factor *= 1.0 + bonus
    return factor


def _codes(build: Build) -> frozenset[str]:
    return frozenset(item.rawcode for item in build.items) | build.talents | build.glyphs


def _type_add(codes: frozenset[str], table: dict[str, float], time: float) -> float:
    bonus = 0.0
    for code, amount in table.items():
        if code in codes:
            bonus += amount
    if "I0QT" in codes:
        bonus += 0.13 + 0.25 * target_hp(time)
    return bonus


def _magic_factors(codes: frozenset[str], time: float, extra: float = 0.0) -> tuple[float, float]:
    """Return (multiplier at 0 mastery from Spellbinder, slope per mastery point).

    Map order: add the type bonuses, multiply that sum by Insanity, then add
    Catharsis, then multiply by Glass Cannon.
    """
    bonus = 1.0 + _type_add(codes, MAGICAL_ADDS, time) + extra
    slope = 0.0
    if "tlum" in codes:
        bonus += 0.05
        slope = 0.005
    if "I0PU" in codes:
        bonus *= 1.15
        slope *= 1.15
    if "I0PS" in codes:
        bonus += 0.30 * target_hp(time)
    if "I0JA" in codes:
        bonus *= 1.15
        slope *= 1.15
    return bonus, slope


def _magical_multiplier(codes: frozenset[str], time: float, mastery_stat: float, extra: float = 0.0) -> float:
    base, slope = _magic_factors(codes, time, extra)
    return base + slope * mastery_stat


def _physical_multiplier(codes: frozenset[str], time: float) -> float:
    bonus = 1.0 + _type_add(codes, PHYSICAL_ADDS, time)
    if "I0JA" in codes:
        bonus *= 1.15
    return bonus


def _ability_cd(base: float, stats: dict, bound: bool = False) -> float:
    temp = stats["cd_temp"] * (0.70 if bound else 1.0)
    return max(0.5, (base * temp - stats["flat_cdr"]) / (1.0 + stats["haste"]))


_TIMELINE: dict[tuple, tuple] = {}  # the removed Priest fight's timeline cache (kept empty for old callers)

_REMOVED = "priest: the Python fight model was removed (2026-12-08); fights run on farm/hybrid/priest_cl.py"


def _timeline_key(*_args, **_kwargs):
    raise RuntimeError(_REMOVED)


def _fight_events(*_args, **_kwargs):
    raise RuntimeError(_REMOVED)


def _cast_spells(*_args, **_kwargs):
    raise RuntimeError(_REMOVED)


def armor_taken(armor: float) -> float:
    if armor > 0:
        return 1 - (armor * ARMOR_FACTOR) / (1 + ARMOR_FACTOR * armor)
    if armor < 0:
        return 2 - (1 - ARMOR_FACTOR) ** (-armor)
    return 1.0


class Sulfuras:
    """Ignite on cast, splash on the next hero attack, and a 10% extra swing.

    The buff does not refresh while it is already up. The splash is 100% of
    primary attribute, magical, to every target. The extra swing copies the
    white hit and is Enhanced, so it takes no type bonus, potency or crit.
    """

    def __init__(self) -> None:
        self.armed = False

    def cast(self) -> None:
        if not self.armed:
            self.armed = True

    def attack(self) -> bool:
        if not self.armed:
            return False
        self.armed = False
        return True


def sulfuras_echo_chance(luck: float) -> float:
    return 0.10 * (1.0 + luck)


_LUCK_LINE = re.compile(r"(?m)^\+(\d+)% Luck\b")


def item_luck(item) -> float:
    """Luck on an item's stat lines ("+8% Luck"), as a fraction. Conditional "Equip: ... +8% Luck" text
    (Cenarion Helm's three-glyph bonus) is not a stat line and is not counted."""
    return sum(int(raw) for raw in _LUCK_LINE.findall(item.tip)) / 100.0


def sheet_luck(build: Build) -> float:
    """ESC luck points, every distinct item's stat-line luck, Glyph of Fortune (I0EJ) +15%."""
    luck = 0.01 * build.luck_points
    seen: set[str] = set()
    for item in build.items:
        if item.rawcode in seen:
            continue
        seen.add(item.rawcode)
        luck += item_luck(item)
    if _has(build, "I0EJ"):
        luck += 0.15
    return luck


def _crit_factor(chance: float, multiplier: float) -> float:
    chance = max(0.0, min(100.0, chance)) / 100
    return 1 + chance * (multiplier - 1)


def score_events(*_args, **_kwargs):
    raise RuntimeError(_REMOVED)


def compile_events(*_args, **_kwargs):
    raise RuntimeError(_REMOVED)


def score_compiled(*_args, **_kwargs):
    raise RuntimeError(_REMOVED)


stats_of = character


def simulate(*_args, **_kwargs) -> Report:
    raise RuntimeError(_REMOVED)


def _ignored_lines(item: Item) -> list[str]:
    handled = (
        "abilities have their base cooldown reduced",
        "bound spell has its base cooldown reduced",
        "Increases the damage dealt by Magical Type effects",
        "Increases damage dealt by Magical and Physical",
        "base attack cooldown",
        "Critical Strike bonus damage",
        "cooldowns of all abilities",
        "cooldown of all abilities",
        "base cooldown of all abilities",
        "Stun you",
        "stun you",
        "Potency at double effectiveness",
        "Magical Type effects benefit from Critical Strike",
        "more damage to enemies below",
        "auto-attacks by",
    )
    lines = []
    for line in item.tip.split("\n"):
        text = line.strip()
        if not (text.startswith("Equip:") or text.startswith("Use:")):
            continue
        if any(phrase in text for phrase in handled):
            continue
        lines.append(text)
    return lines
