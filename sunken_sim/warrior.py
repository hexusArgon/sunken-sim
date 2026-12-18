"""Warrior fight for Sunken City, level 6.

Unit O00F. Strength 30 + 3.0, agility 12 + 1.2, intellect 8 + 0.8.
White hit is 24 + 1 die, attack cooldown 1.85, attack type normal, primary STR.
Ability rank is 1. Spec level on A0KO: 1 Protection, 2 Arms, 3 Fury.

Bloodthirst A0CS, Whirlwind A0LL, Battle Shout A0E9, Demoralizing Shout A0LU,
Ignore Pain A0KN (survivability, not scored). Healing is not scored.
"""

from __future__ import annotations

import re

from sunken_sim.attack_procs import from_stats as attack_procs
from sunken_sim.ledger import Ledger, attach
from sunken_sim.pressure import max_hp
from sunken_sim.shadow import (
    item_luck,
    sulfuras_echo_chance,
    CAST_BACKSWING,
    CAST_POINT,
    DUMMY_ARMOR,
    FIGHT,
    LEVEL,
    MAGICAL_ADDS,
    PHYSICAL_ADDS,
    Build,
    Report,
    Sulfuras,
    _copy_value,
    _crit_factor,
    _execute_factor,
    _mana_regen,
    _passive_mana,
    _wears,
    armor_taken,
    attack_mana_gain,
    cast_mana_back,
    target_hp,
)
from sunken_sim.stacking import stack_fields

BASE_STR = int(30 + (LEVEL - 1) * 3.0)
BASE_AGI = int(12 + (LEVEL - 1) * 1.2)
BASE_INT = int(8 + (LEVEL - 1) * 0.8)
WHITE_BASE = 25.0
SWING = 1.85
BASE_MANA = 120.0
BASE_HP = 300.0
BASE_ARMOR = 4.0

SPECS = ("protection", "arms", "fury")
HERO_CLASS = "Warrior"
RANK = 1

TALENT_SHOCKWAVE = "I0I2"
TALENT_THIRST = "I0HI"
TALENT_RELENTLESS = "I01I"
TALENT_PAIN_TRAIN = "I02U"
TALENT_TITANS_GRIP = "I07J"
TALENT_SUNDER = "I0IU"
TALENT_BERSERKER_RAGE = "I08M"
TALENT_BLADESTORM = "I07G"
TALENT_SLAUGHTERHOUSE = "I0O1"
TALENT_NEXT_PAGE = "I0MD"
TALENT_DOUBLE_TIME = "I0I7"
TALENT_BRUTALITY = "I07I"
TALENT_WARCRY = "I0FO"
TALENT_HELLSCREAM = "I0FC"
TALENT_TENACITY = "I0FJ"
TALENT_WEAPONS_MASTER = "I0GR"
TALENT_DEMOLISH = "I08I"
TALENT_BATTLE_SCARS = "I08K"
TALENT_LIVING_SHIELD = "I0O2"
TALENT_PREV_PAGE = "I0MC"

TALENTS = {
    TALENT_SHOCKWAVE: "Shockwave",
    TALENT_THIRST: "Thirst for Battle",
    TALENT_RELENTLESS: "Relentless Strikes",
    TALENT_PAIN_TRAIN: "Pain Train",
    TALENT_TITANS_GRIP: "Titan's Grip",
    TALENT_SUNDER: "Sunder Armor",
    TALENT_BERSERKER_RAGE: "Berserker Rage",
    TALENT_BLADESTORM: "Bladestorm",
    TALENT_SLAUGHTERHOUSE: "Slaughterhouse",
    TALENT_DOUBLE_TIME: "Double Time",
    TALENT_BRUTALITY: "Brutality",
    TALENT_WARCRY: "Warcry",
    TALENT_HELLSCREAM: "Hellscream",
    TALENT_TENACITY: "Tenacity",
    TALENT_WEAPONS_MASTER: "Weapons Master",
    TALENT_DEMOLISH: "Demolish",
    TALENT_BATTLE_SCARS: "Battle Scars",
    TALENT_LIVING_SHIELD: "Living Shield",
}

IGNORED_TALENTS = frozenset(
    {
        TALENT_NEXT_PAGE,
        TALENT_PREV_PAGE,
        TALENT_THIRST,
        TALENT_TENACITY,
        TALENT_BATTLE_SCARS,
        TALENT_LIVING_SHIELD,
        TALENT_HELLSCREAM,
    }
)

BT_CD = 6.0
BT_MANA = 10.0
WW_CD = 8.0
WW_MANA = 15.0
SHOUT_CD = 10.0
SHOUT_MANA = 10.0
SHOUT_DUR = 4.0
DEMO_CD = 10.0
DEMO_MANA = 10.0

GLYPH_UNSEALED = "I0AV"
GLYPH_GLASS = "I0JA"
GLYPH_FORTITUDE = "I07B"
GLYPH_SUPREMACY = "I0EK"
GLYPH_ANIMOSITY = "I0HC"
GLYPH_MINDHASTE = "I0OF"
GLYPH_FORTUNE = "I0EJ"
GLYPH_BATTLE_FRENZY = "I0GZ"
GLYPH_BLOOD_VIOLENCE = "I0H6"
FIRE_ORB = "I07O"
FROST_ORB = "I0NS"
GALACTIC_FURY = "I0JO"
SULFURON_GLOVES = "I0QT"
SPELLBINDER = "tlum"
ITEM_WW_BONUS = "I0NX"
ITEM_BT_BONUS = "I0NY"


ITEM_SUNDER = "I0NQ"  # class item: Sunder Armor's penetration without the talent (ArmorDamage_Increase)
ENRAGE_BS = 8  # expiry points kept for the Enrage buff (expiry_buff, as the GPU kernels)

_HEALTH_LINE = re.compile(r"^\+\s*(\d+)\s+Health\s*$", re.I | re.M)


def _has(build: Build, code: str) -> bool:
    return code in build.talents or code in build.glyphs


def stats_of(build: Build) -> dict[str, float]:
    strength = float(BASE_STR)
    agility = float(BASE_AGI)
    intel = float(BASE_INT)
    potency = 0.5 * build.potency_points
    mastery = float(build.mastery_points)
    damage = 0.0
    crit = float(build.crit_points)
    rating = 0.0
    haste = 0.0
    attack_speed = 0.0
    damage_pct = 0.0
    armor_pen = 0.0
    spell_crit = False
    spell_mult = 1.50
    executes: list[tuple[float, float]] = []
    auto_pct = 1.0
    attack_potency = 1.0
    magic_add = 0.0
    phys_add = 0.0
    mana_flat = 0.0
    health_flat = 0.0
    luck = 0.01 * build.luck_points
    # ESC menu (beyond crit/potency/luck/mastery)
    haste += 0.01 * getattr(build, "haste_points", 0)
    attack_speed += 0.02 * getattr(build, "attack_speed_points", 0)
    damage += 2.0 * getattr(build, "damage_points", 0)
    mana_flat += 20.0 * getattr(build, "mana_points", 0)
    seen: set[str] = set()
    for item in build.items:
        first = item.rawcode not in seen
        seen.add(item.rawcode)
        bonus = stack_fields(item.rawcode)
        strength += _copy_value(item.rawcode, "strength", item.strength, first)
        strength += _copy_value(item.rawcode, "all_stats", item.all_stats, first)
        agility += _copy_value(item.rawcode, "agility", item.agility, first)
        agility += _copy_value(item.rawcode, "all_stats", item.all_stats, first)
        intel += _copy_value(item.rawcode, "intel", item.intel, first)
        intel += _copy_value(item.rawcode, "all_stats", item.all_stats, first)
        if first and bonus.get("primary") and not item.strength and not item.all_stats:
            strength += bonus["primary"]
        elif not first:
            strength += bonus.get("primary", 0)
        potency += _copy_value(item.rawcode, "potency", item.potency, first)
        mastery += _copy_value(item.rawcode, "mastery", item.mastery, first)
        damage += _copy_value(item.rawcode, "damage", item.damage, first)
        crit += _copy_value(item.rawcode, "crit", item.crit, first)
        rating += _copy_value(item.rawcode, "crit_rating", item.crit_rating, first)
        haste += _copy_value(item.rawcode, "haste", item.haste, first) / 100
        attack_speed += _copy_value(item.rawcode, "attack_speed", item.attack_speed, first) / 100
        if first:
            both = item.damage_pct / 100.0 - item.source_pct / 100.0
            magic_add += MAGICAL_ADDS.get(item.rawcode, 0.0)
            phys_add += PHYSICAL_ADDS.get(item.rawcode, 0.0)
            magic_add += item.source_pct / 100.0
            phys_add += item.source_pct / 100.0
            if item.rawcode not in MAGICAL_ADDS and item.rawcode not in PHYSICAL_ADDS:
                magic_add += both
                phys_add += both
            if item.rawcode not in (FIRE_ORB, FROST_ORB):
                armor_pen += item.armor_pen
            spell_crit = spell_crit or item.spell_crit
            if item.spell_crit and "65%" in item.tip:
                spell_mult = 1.65
            if item.execute_pct > 0:
                executes.append((item.execute_below, item.execute_pct))
            auto_pct += item.auto_pct
            if item.double_attack_potency:
                attack_potency = 2.0
            damage_pct += item.damage_pct / 100.0
            mana_flat += item.mana
            luck += item_luck(item)  # stat-line luck only (shadow.item_luck)
            for raw in _HEALTH_LINE.findall(item.tip):
                health_flat += int(raw)
    if _has(build, TALENT_TITANS_GRIP):
        strength += 4 + LEVEL  # A0R9: udg_TitansGrip_Stats = 4 + hero level, STR and AGI
        agility += 4 + LEVEL
    if _has(build, TALENT_WEAPONS_MASTER):
        mastery += 10.0
    if _has(build, TALENT_DEMOLISH):
        crit += 5.0
    if _has(build, GLYPH_FORTITUDE):
        strength += 4 + 2 * LEVEL
    if _has(build, GLYPH_SUPREMACY):
        mastery += 20
    if _has(build, GLYPH_ANIMOSITY):
        crit += 12
        rating += 0.15
    if _has(build, GLYPH_MINDHASTE):
        haste += 0.07
    # Battle Frenzy: fight-time proc in attack_procs (was a flat +0.10 until 2026-12-18)
    if _has(build, GLYPH_UNSEALED) and not any(item.rawcode == GLYPH_UNSEALED for item in build.items):
        magic_add += 0.18
        phys_add += 0.18
    agility_speed = min(1.0, 0.004 * agility)
    attack_speed = min(4.0, max(-0.8, attack_speed + agility_speed))
    flat_cdr = 0.20 if _has(build, GLYPH_MINDHASTE) else 0.0
    codes = {item.rawcode for item in build.items}
    for code, seconds in (("I096", 0.50), ("I03C", 0.50), ("I00L", 1.50)):
        if code in codes:
            flat_cdr += seconds
    if "I00Y" in codes:
        flat_cdr -= 1.00
    cd_temp = 1.0
    if "I07P" in codes:
        cd_temp *= 0.92
    if "I048" in codes:
        cd_temp *= 0.87
    cd_temp *= 1.0 + 0.12 * sum(item.rawcode == "I0FW" for item in build.items) + 0.10 * sum(
        item.rawcode == SULFURON_GLOVES for item in build.items
    )
    if _has(build, GLYPH_FORTUNE):
        luck += 0.15
    mana_max = BASE_MANA + 7.0 * intel + mana_flat
    passive = _passive_mana(build.items)
    regen = _mana_regen(build, intel, mana_max, build.items)
    cast_stun_lock = 0.0
    seen_stun: set[str] = set()
    for item in build.items:
        if item.rawcode in seen_stun:
            continue
        seen_stun.add(item.rawcode)
        if item.cast_stun_chance and item.cast_stun_duration > 0:
            cast_stun_lock += item.cast_stun_chance * item.cast_stun_duration
    hp = max_hp(BASE_HP, strength) + health_flat
    sunder = _has(build, TALENT_SUNDER) or ITEM_SUNDER in codes
    return {
        "str": strength,
        "agi": agility,
        "int": intel,
        "potency": potency,
        "mastery": mastery,
        "damage": damage,
        "crit": crit,
        "rating": rating,
        "haste": haste,
        "attack_speed": attack_speed,
        "damage_pct": damage_pct,
        "magic_add": magic_add,
        "phys_add": phys_add,
        "armor_pen": armor_pen,
        "spell_crit": 1.0 if spell_crit else 0.0,
        "spell_mult": spell_mult,
        "executes": executes,
        "auto_pct": auto_pct,
        "attack_potency": attack_potency,
        "cd_temp": cd_temp,
        "flat_cdr": flat_cdr,
        "glass": 1.0 if _has(build, GLYPH_GLASS) or GLYPH_GLASS in codes else 0.0,
        "spellbinder": 1.0 if SPELLBINDER in codes else 0.0,
        "sulfuron": 1.0 if SULFURON_GLOVES in codes else 0.0,
        "galactic": 1.0 if GALACTIC_FURY in codes else 0.0,
        "fire_orb": 1.0 if FIRE_ORB in codes else 0.0,
        "ww_item": 1.0 if ITEM_WW_BONUS in codes else 0.0,
        "bt_item": 1.0 if ITEM_BT_BONUS in codes else 0.0,
        "sunder": 1.0 if sunder else 0.0,
        "luck": luck,
        "mana_max": mana_max,
        "mana_regen": regen,
        "cast_stun_lock": cast_stun_lock,
        "hp": hp,
        "titans_grip": 1.0 if _has(build, TALENT_TITANS_GRIP) else 0.0,
        "weapons_master": 1.0 if _has(build, TALENT_WEAPONS_MASTER) else 0.0,
        "demolish": 1.0 if _has(build, TALENT_DEMOLISH) else 0.0,
        "slaughterhouse": 1.0 if _has(build, TALENT_SLAUGHTERHOUSE) else 0.0,
        "relentless": 1.0 if _has(build, TALENT_RELENTLESS) else 0.0,
        "brutality": 1.0 if _has(build, TALENT_BRUTALITY) else 0.0,
        "berserker_rage": 1.0 if _has(build, TALENT_BERSERKER_RAGE) else 0.0,
        "double_time": 1.0 if _has(build, TALENT_DOUBLE_TIME) else 0.0,
        **passive,
    }


def _cooldown(base: float, haste: float, stats: dict) -> float:
    return max(0.5, (base * stats["cd_temp"] - stats["flat_cdr"]) / (1.0 + haste))


def _chance(value: float) -> float:
    return max(0.0, min(1.0, value))


class _Buff:
    """expiry_buff._Buff of the GPU kernels: a probability split over expiry times (Enrage)."""

    __slots__ = ("e", "m")

    def __init__(self) -> None:
        self.e: list[float] = []
        self.m: list[float] = []

    def mass(self, now: float) -> float:
        total = 0.0
        for e, m in zip(self.e, self.m):
            if now <= e:
                total += m
        return total

    def maybe(self, now: float, duration: float, p: float) -> None:
        """The buff is (re)applied with probability p at now for duration."""
        active = self.mass(now)
        e2: list[float] = []
        m2: list[float] = []
        for e, m in zip(self.e, self.m):
            if now <= e:
                e2.append(e)
                m2.append(m * (1.0 - p))
        added = p * active + p * (1.0 - active)
        until = now + duration
        if e2 and e2[-1] == until:
            m2[-1] = m2[-1] + added
        else:
            e2.append(until)
            m2.append(added)
        while len(e2) > ENRAGE_BS:
            k = 0
            for j in range(1, len(m2) - 1):
                if m2[j] < m2[k]:
                    k = j
            m2[k + 1] = m2[k + 1] + m2[k]
            del e2[k]
            del m2[k]
        self.e, self.m = e2, m2


# damage kinds (PreDamage_Increase / ArmorDamage_Increase of the map)
_ATTACK = 0  # IsDamageAttack, no type: auto attack, Bloodthirst's strike (ATTACK_TYPE_MELEE)
_PHYS = 1    # Physical Type spell (Spells): Whirlwind, Bloodthirst, Demoralizing Shout, Shockwave
_MAGIC = 2   # Magical Type spell: the Sulfuras splash
_PLAIN = 3   # untyped spell: the Fire Orb splash


def simulate(build: Build, targets: int = 5, spec: str = "arms") -> Report:
    """Warrior fight on the map's triggers (2026-12-18 rework, docs/warrior.md)."""
    if spec not in SPECS:
        raise ValueError(spec)
    if targets < 1:
        raise ValueError(targets)
    stats = stats_of(build)
    has = lambda code: _has(build, code)  # noqa: E731
    luck_mult = 1.0 + stats["luck"]
    fury = spec == "fury"
    arms = spec == "arms"
    mastery = stats["mastery"]
    mastery_mult = 1.40 if stats["weapons_master"] else 1.00
    arms_mult = (1.0 + (0.10 + 0.006 * mastery) * mastery_mult) if arms else 1.0
    # ArmorDamage_Increase: items and Sunder (+4 Fury / +2) on attacks; Sunder on Physical Type (+4 Arms / +2)
    sunder_attack = (4.0 if fury else 2.0) if stats["sunder"] else 0.0
    sunder_phys = (4.0 if arms else 2.0) if stats["sunder"] else 0.0
    taken = (
        armor_taken(DUMMY_ARMOR - (stats["armor_pen"] + sunder_attack)),
        armor_taken(DUMMY_ARMOR - sunder_phys),
        armor_taken(DUMMY_ARMOR),
        armor_taken(DUMMY_ARMOR),
    )
    plain_taken = armor_taken(DUMMY_ARMOR)
    # Enrage (A0LQ -> B07F): 10% (Titan's Grip 30%) x Luck on the warrior's attacks; 4 s, Berserker Rage level 2: 6 s
    enrage_p = _chance((0.30 if stats["titans_grip"] else 0.10) * luck_mult)
    enrage_dur = 6.0 if stats["berserker_rage"] else 4.0
    enrage_amp = 0.10 * (1.50 if stats["berserker_rage"] else 1.0)
    relentless = _chance(0.25 * luck_mult) * 0.80 if stats["relentless"] else 0.0
    cleave_p = _chance((30.0 + 5.0 * RANK) / 100.0 * luck_mult)
    double_p = _chance(0.20 * luck_mult) if stats["double_time"] else 0.0
    slaughter = 15.0 + 2.0 * stats["agi"] if stats["slaughterhouse"] else 0.0

    shout_cd = SHOUT_CD - (2.0 if spec == "protection" else 0.0)
    demo_cd = DEMO_CD - (2.0 if spec == "protection" else 0.0)

    sources = Ledger({
        "Автоатака": 0.0,
        "Bloodthirst": 0.0,
        "Bloodthirst (удар)": 0.0,
        "Whirlwind": 0.0,
        "Whirlwind (cleave)": 0.0,
        "Demoralizing Shout": 0.0,
        "Shockwave": 0.0,
        "Всплеск огня": 0.0,
    })
    haste = stats["haste"]
    enrage = _Buff()
    procs = attack_procs(build, stats, stats["luck"])
    actions: list[tuple[float, str]] = []
    mana = stats["mana_max"]
    mana_time = 0.0
    sulfuras = Sulfuras() if _wears(build, "I0BR") else None
    cast_time = CAST_POINT + CAST_BACKSWING
    ready = {"shout": 0.0, "ww": 0.0, "bt": 0.0, "demo": 0.0 if arms else FIGHT}
    last_cast = None
    shout_until = -1.0
    bt_flag = False

    def pool(when: float) -> float:
        """DamageIncrease_Amount: Brutality +0.25 below 40% target health"""
        if stats["brutality"] and target_hp(when) < 0.40:
            return 1.0 + 0.25
        return 1.0

    def speed_of(now: float, e: float) -> float:
        """AttackSpeed_Stat with Enrage on (e = 1) or off: Fury +0.15 (Attack_Speed_Tooltip), Battle Frenzy, crit AS"""
        speed = stats["attack_speed"] + procs.bonus(now)
        if fury:
            speed += 0.15 * e
        return min(4.0, max(-0.8, speed))

    def state_amount(kind: int, raw: float, pot_scale: float, when: float, e: float) -> float:
        amount = raw + stats["potency"] * pot_scale
        amount *= pool(when)
        if kind == _PHYS:
            bonus = 1.0 + stats["phys_add"]
            if stats["sulfuron"]:
                bonus += 0.13 + 0.25 * target_hp(when)
            amount *= bonus
        elif kind == _MAGIC:
            bonus = 1.0 + stats["magic_add"]
            if stats["sulfuron"]:
                bonus += 0.13 + 0.25 * target_hp(when)
            if stats["spellbinder"]:
                bonus += 0.05 + 0.005 * mastery
            amount *= bonus
        elif kind == _ATTACK:
            increase = 1.0 + relentless
            if stats["titans_grip"]:
                increase += speed_of(when, e)
            amount *= increase
        amount *= 1.0 + enrage_amp * e
        if stats["glass"]:
            amount *= 1.15
        chance = stats["crit"] + (10.0 * e if fury else 0.0)
        if kind == _ATTACK:
            mult = 2.0 + stats["rating"]
        elif kind == _PHYS and stats["demolish"]:
            mult = 1.40 + stats["rating"]
        elif kind == _MAGIC and stats["spell_crit"]:
            mult = stats["spell_mult"] + stats["rating"]
        else:
            return amount
        c = max(0.0, min(100.0, chance)) / 100.0
        # Slaughterhouse: + 15 + 2 AGI to a critical strike before the multiplier
        return amount * (1.0 + c * (mult - 1.0)) + c * slaughter * mult

    def hit(name: str, kind: int, raw: float, pot_scale: float, when: float, count: float) -> float:
        """Expected damage of one instance on one target (Enrage on with its mass), added count times."""
        m = enrage.mass(when)
        amount = state_amount(kind, raw, pot_scale, when, 0.0)
        if m > 0.0:
            amount = (1.0 - m) * amount + m * state_amount(kind, raw, pot_scale, when, 1.0)
        execute = _execute_factor(stats, when)
        dealt = amount * taken[kind] * execute
        sources.add_exec(name, dealt * count, when, execute)
        return dealt

    def attack_after(dealt: float, when: float) -> None:
        """Every warrior attack: the Whirlwind cleave (ENHANCED share of the dealt damage, other targets)."""
        if targets > 1 and cleave_p > 0.0:
            ratio = 0.40 + (0.10 if ready["ww"] > when else 0.0)
            amount = cleave_p * ratio * dealt * plain_taken
            sources.add_exec("Whirlwind (cleave)", amount * (targets - 1), when, 1.0)
            note_damage_mana(cleave_p * (targets - 1))

    def dcs(now: float) -> float:
        value = WHITE_BASE + 0.75 * stats["str"] + stats["damage"]
        if now < shout_until:
            if has(TALENT_WARCRY):
                value += 15.0 + 20.0 * RANK
            else:
                value += 10.0 + 15.0 * RANK
        return value

    def recover(now: float) -> None:
        nonlocal mana, mana_time
        if now > mana_time and mana < stats["mana_max"]:
            mana = min(stats["mana_max"], mana + stats["mana_regen"] * (now - mana_time))
        mana_time = now

    def pay(cost: float, now: float) -> bool:
        nonlocal mana
        recover(now)
        if mana < cost:
            return False
        mana -= cost
        mana = min(stats["mana_max"], mana + cast_mana_back(cost, stats))
        return True

    def note_damage_mana(count: float) -> None:
        nonlocal mana
        if stats["damage_mana_pct"]:
            mana = min(stats["mana_max"], mana + stats["damage_mana_pct"] * stats["mana_max"] * count)

    def cast(name: str, now: float, base_cd: float) -> float:
        """Cooldown from the press; Double Time at the effect: 20% x Luck, the previous ability's cooldown ends."""
        nonlocal last_cast
        if sulfuras is not None:
            sulfuras.cast()
        cd = _cooldown(base_cd, haste, stats)
        ready[name] = now + cd
        if double_p > 0.0:
            effect = now + CAST_POINT
            if last_cast is not None and ready[last_cast] > effect:
                ready[last_cast] = ready[last_cast] - double_p * (ready[last_cast] - effect)
            last_cast = name
        return now + cast_time + stats["cast_stun_lock"]

    def attack_interval(now: float) -> float:
        swing = SWING * (1.20 if stats["galactic"] else 1.0)
        if stats["titans_grip"]:
            return swing  # Attack_Speed_Tooltip: the cooldown stays at the base, the speed goes into Attack_Increase
        m = enrage.mass(now) if fury else 0.0
        speed = speed_of(now, 0.0)
        if m > 0.0:
            speed = min(4.0, max(-0.8, speed + 0.15 * m))
        return swing / (1.0 + speed)

    next_attack = 0.0
    busy = 0.0
    guard = 0
    while True:
        guard += 1
        if guard > 200000:
            break
        moment = min(next_attack, ready["bt"], ready["ww"], ready["shout"], ready["demo"])
        if moment >= FIGHT:
            break
        if moment < busy:
            if moment == next_attack:
                next_attack = busy
            else:
                for key in ("bt", "ww", "shout", "demo"):
                    if moment == ready[key]:
                        ready[key] = busy
                        break
            continue
        # Priority: Battle Shout (keep up) > Whirlwind > Bloodthirst > Demoralizing Shout (Arms)
        if moment == ready["shout"]:
            if not pay(SHOUT_MANA, moment):
                ready["shout"] = moment + 0.25
                continue
            actions.append((moment, "Battle Shout"))
            shout_until = moment + CAST_POINT + SHOUT_DUR
            busy = cast("shout", moment, shout_cd)
            next_attack = max(next_attack, busy)
            continue
        if moment == ready["ww"]:
            if not pay(WW_MANA, moment):
                ready["ww"] = moment + 0.25
                continue
            actions.append((moment, "Whirlwind"))
            hit_t = moment + CAST_POINT
            raw = (65.0 * RANK - 10.0) + 0.75 * dcs(hit_t)
            if has(TALENT_PAIN_TRAIN):
                raw += 0.50 * stats["str"]
            raw *= arms_mult
            if stats["ww_item"]:
                raw *= 1.25
            busy = cast("ww", moment, WW_CD)
            hit("Whirlwind", _PHYS, raw, 1.0, hit_t, targets)
            note_damage_mana(targets)
            next_attack = max(next_attack, busy)
            continue
        if moment == ready["bt"]:
            if not pay(BT_MANA, moment):
                ready["bt"] = moment + 0.25
                continue
            actions.append((moment, "Bloodthirst"))
            hit_t = moment + CAST_POINT
            raw = 75.0 * RANK + 0.50 * dcs(hit_t) + 0.05 * stats["hp"]
            if has(TALENT_PAIN_TRAIN):
                raw += 0.75 * stats["str"]
            raw *= arms_mult
            busy = cast("bt", moment, BT_CD)
            hit("Bloodthirst", _PHYS, raw, 1.0, hit_t, 1.0)
            note_damage_mana(1)
            if has(TALENT_SHOCKWAVE):
                # Shockwave: 0.15 x Bloodthirst_Damage, a line through the target: every dummy (they stand together)
                hit("Shockwave", _PHYS, 0.15 * raw, 1.0, hit_t, targets)
                note_damage_mana(targets)
            bt_flag = True
            next_attack = max(next_attack, busy)
            continue
        if moment == ready["demo"]:
            if not pay(DEMO_MANA, moment):
                ready["demo"] = moment + 0.25
                continue
            actions.append((moment, "Demoralizing Shout"))
            hit_t = moment + CAST_POINT
            raw = 20.0 + 0.25 * dcs(hit_t) + 0.05 * stats["hp"]
            busy = cast("demo", moment, demo_cd)
            hit("Demoralizing Shout", _PHYS, raw, 1.0, hit_t, targets)
            note_damage_mana(targets)
            next_attack = max(next_attack, busy)
            continue
        if moment == next_attack:
            recover(moment)
            power = dcs(moment)
            crit_now = stats["crit"] + (10.0 * enrage.mass(moment) if fury else 0.0)
            attacks = 1
            if bt_flag:
                # PreDamage_Heroes: the next warrior attack deals Bloodthirst's strike first (ATTACK_TYPE_MELEE attack)
                bt_flag = False
                extra = 20.0 + 20.0 * RANK + 0.75 * power
                if fury:
                    extra += 15.0 + 2.0 * mastery
                if stats["bt_item"]:
                    extra *= 1.50
                dealt = hit("Bloodthirst (удар)", _ATTACK, extra, stats["attack_potency"], moment, 1.0)
                note_damage_mana(1)
                attack_after(dealt, moment)
                procs.on_attack(moment, crit_now)
                attacks = 2
            dealt = hit("Автоатака", _ATTACK, power, stats["attack_potency"], moment, stats["auto_pct"])
            mana = min(stats["mana_max"], mana + attack_mana_gain(stats))
            note_damage_mana(1)
            attack_after(dealt, moment)
            if stats["fire_orb"]:
                hit("Всплеск огня", _PLAIN, 20.0 + 0.35 * stats["str"], 1.0, moment, targets)
                note_damage_mana(targets)
            if sulfuras is not None:
                if sulfuras.attack():
                    hit("Sulfuras", _MAGIC, stats["str"], 1.0, moment, targets)
                    note_damage_mana(targets)
                # the echo: DAMAGE_TYPE_ENHANCED, no Potency, no pool, no type, no crit
                execute = _execute_factor(stats, moment)
                echo = power * plain_taken * execute * sulfuras_echo_chance(stats["luck"])
                sources.add_exec("Sulfuras (удар)", echo, moment, execute)
            procs.on_attack(moment, crit_now)
            # Enrage: the dummy's bloodlust lands after the attacks of this moment (one try per attack instance)
            if enrage_p > 0.0:
                for _ in range(attacks):
                    enrage.maybe(moment, enrage_dur, enrage_p)
            next_attack = moment + attack_interval(moment)
            continue
        break

    total = sum(sources.values())
    recover(FIGHT)
    mana_left = 0.0 if stats["mana_max"] <= 0 else 100.0 * mana / stats["mana_max"]
    return attach(Report(build, total / FIGHT, total, sources, actions, stats, targets, mana_left=mana_left))


def best_points(build: Build, targets: int, spec: str) -> tuple[float, dict[str, int]]:
    from sunken_sim.esc import apply_points, greedy_points, points_payload

    def score(pts: dict) -> float:
        trial = apply_points(build, pts)
        report = simulate(trial, targets, spec)
        return report.dps

    dps, pts = greedy_points(score)
    return dps, points_payload(pts)
