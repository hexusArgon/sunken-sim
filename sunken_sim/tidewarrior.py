"""Tidewarrior fight for Sunken City (map 2.5.2c triggers, 2026-12-23 rework; docs/tidewarrior.md).

Unit H01H: strength 26 + 2.6, agility 12.5 + 1.3, intellect 11 + 1.1 per level; Amplify Damage A0HI rank 1 adds + 5 STR and
+ 5 AGI (green). White hit 22 + 1d1 = 23 plus 0.75 x STR (DCS); attack cooldown 1.85, siege, melee. Primary STR. Ability
rank 1. Spec level on A0JA: 1 Myrmidon, 2 Guardian.

Damage kinds: attacks (the auto attack, the passive Tidal Strike's extra attack, NextDamageIsAttack) have no damage type,
crit and take the item penetration; Tidal Strike below 25% crit, Tail Slam and Magic Trident are Magical Type spells; the
summons (murlocs, The One From Below, the Amplify Damage and Octopus hits dealt by the murlocs) are untyped: Potency, Pet
Damage, the owner's DamageIncrease entries, Glass Cannon, the summon crit on attacks. Coastal Swing is ENHANCED: 17% of the
dealt damage through the armour of the other targets again. Kraken's Lair, Wrath of Azshara, Ocean Shield and Coral Trident
need incoming hits or the hero's health (the GPU kernel's incoming layer).
"""

from __future__ import annotations

import re

from sunken_sim.attack_procs import from_stats as attack_procs
from sunken_sim.ledger import Ledger, attach
from sunken_sim.pressure import max_hp
from sunken_sim.shadow import (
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
    _mana_regen,
    _passive_mana,
    _wears,
    armor_taken,
    attack_mana_gain,
    cast_mana_back,
    item_luck,
    sulfuras_echo_chance,
    target_hp,
)
from sunken_sim.stacking import stack_fields

WHITE_STR = int(26 + (LEVEL - 1) * 2.6)  # H01H ustr/ustp
WHITE_AGI = int(13 + (LEVEL - 1) * 1.3)  # uagi unset: the 13 of Hpal; uagp 1.3
WHITE_INT = int(11 + (LEVEL - 1) * 1.1)  # uint/uinp
AMPLIFY_STR = 5  # A0HI L1 Istr
AMPLIFY_AGI = 5  # A0HI L1 Iagi
BASE_STR = WHITE_STR + AMPLIFY_STR
BASE_AGI = WHITE_AGI + AMPLIFY_AGI
BASE_INT = WHITE_INT
WHITE_BASE = 23.0  # DCS BaseDamage 22 + 1
SWING = 1.85
BASE_MANA = 120.0
BASE_HP = 300.0

SPECS = ("myrmidon", "guardian")
HERO_CLASS = "Tidewarrior"
RANK = 1

TALENT_COASTAL = "I0MO"
TALENT_EVOLUTION = "I0LI"
TALENT_OCEAN_SHIELD = "I05P"
TALENT_ANGLER = "I0LN"
TALENT_RISING = "I0LK"
TALENT_SHIPWRECKER = "I0MI"
TALENT_KRAKEN = "I05R"
TALENT_MAGIC_TRIDENT = "I0LM"
TALENT_CORAL = "I05G"
TALENT_OCTOPUS = "I0LL"
TALENT_PRESSURE = "I0LJ"
TALENT_TREASURES = "I04N"
TALENT_GORLOC = "I0LH"
TALENT_AZSHARA = "I0LG"
TALENT_STORM = "I05I"
TALENT_NEXT_PAGE = "I0MD"
TALENT_PREV_PAGE = "I0MC"

TALENTS = {
    TALENT_COASTAL: "Coastal Swing",
    TALENT_EVOLUTION: "Advanced Evolution",
    TALENT_OCEAN_SHIELD: "Ocean Shield",
    TALENT_ANGLER: "Aspect of the Angler",
    TALENT_RISING: "Rising Tides",
    TALENT_SHIPWRECKER: "Shipwrecker",
    TALENT_KRAKEN: "Kraken's Lair",
    TALENT_MAGIC_TRIDENT: "Magic Trident",
    TALENT_CORAL: "Coral Trident",
    TALENT_OCTOPUS: "Aspect of the Octopus",
    TALENT_PRESSURE: "Ocean Pressure",
    TALENT_TREASURES: "Treasures of Atlantis",
    TALENT_GORLOC: "Spawn Gorloc",
    TALENT_AZSHARA: "Wrath of Azshara",
    TALENT_STORM: "Storm Trident",
}

# Scored by the GPU kernel's incoming layer only (see the docstring); pages are UI only. Spawn Gorloc is scored (Frost
# Armor is defensive, the Gorloc loses Sea Hunter).
IGNORED_TALENTS = frozenset({
    TALENT_OCEAN_SHIELD, TALENT_CORAL, TALENT_KRAKEN, TALENT_AZSHARA, TALENT_NEXT_PAGE, TALENT_PREV_PAGE,
})

TIDAL_CD, TIDAL_MANA, TIDAL_DUR = 6.0, 10.0, 4.0  # A0BT
TAIL_CD, TAIL_MANA, TAIL_STUN = 9.0, 15.0, 1.5  # A0D8, A0ED L5
CALL_CD, CALL_MANA = 10.0, 20.0  # A0B7
OFB_CD, OFB_MANA = 18.0, 30.0  # A089
SERP_CD, SERP_MANA, SERP_DUR = 12.0, 15.0, 8.0  # A0MD / A0MY
CHANNEL = 0.75  # ANcl Ncl1 follow-through on A0B7 / A089
SERP_PASSIVE_CRIT = 12.0
MAX_STACKS = 8
MURLOC_BASE = 5.0  # n03E ua1b 4 + 1d1
MURLOC_SWING = 1.4
MURGUL_SWING = 1.1  # n042
TIDAL_AURA = 0.10  # A09X / B03G (Rising Tides): the Tidewarrior and, through Summons_AS (A0QG), the murlocs
MURLOC_MANA_MAX = 60.0  # umpm (umpi 100 clamps to 60)
MURLOC_REGEN = 1.0  # umpr
HUNTER_MANA, HUNTER_CD, HUNTER_DUR, HUNTER_CRIT = 30.0, 5.0, 10.0, 20.0  # A0K7 / B03A
MURGUL_ARMOR, MURGUL_DUR = 2.0, 3.0  # A079
OFB_LIFE = 8.0
OFB_LIFE_GUARDIAN = 10.0
OFB_FIRES = 4  # n041 has A0A4 four times
GUARDIAN_PEN = 4.0
COASTAL_RATIO = 0.17
RELICS = frozenset({
    "I0BB", "I0QN", "I06B", "I0GQ", "I0AL", "I055", "I02T", "I0NI", "I07W", "I0HR", "I04J", "I0JO", "I06S",
})

GLYPH_UNSEALED = "I0AV"
GLYPH_GLASS = "I0JA"
GLYPH_FORTITUDE = "I07B"
GLYPH_SUPREMACY = "I0EK"
GLYPH_ANIMOSITY = "I0HC"
GLYPH_MINDHASTE = "I0OF"
GLYPH_FORTUNE = "I0EJ"
GLYPH_BATTLE_FRENZY = "I0GZ"
GLYPH_BEASTFURY = "I0OH"
FIRE_ORB = "I07O"
FROST_ORB = "I0NS"
GALACTIC_FURY = "I0JO"
SULFURON_GLOVES = "I0QT"
SPELLBINDER = "tlum"
ARUZAL = "I052"
ITEM_MARK_OF_THE_WILD = "I06B"  # summons + 0.18 DamageIncrease; with mana + 40 max mana, else + 7 crit
ITEM_PREDAPLANT_THORN = "I05W"  # attacks of the hero and of the summons: Potency x 2; summon crit + 0.20
ITEM_REXXAR = "I04A"  # summon attacks + 0.50 DamageIncrease
ITEM_PACKLEADER = "I0GQ"  # summons + 25% attack speed
ITEM_HUNTMASTER = "I0NL"  # summons + 15% attack speed
ITEM_SKYFEATHER = "I0T2"  # summon damage restores the hero's mana and the summon's mana

_HEALTH_LINE = re.compile(r"^\+\s*(\d+)\s+Health\s*$", re.I | re.M)
_PET_LINE = re.compile(r"^\+\s*(\d+)%\s+Pet Damage\s*$", re.I | re.M)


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
    auto_pct = 1.0
    attack_potency = 1.0
    magic_add = 0.0
    phys_add = 0.0
    mana_flat = 0.0
    health_flat = 0.0
    pet_damage = 0.0
    luck = 0.01 * build.luck_points
    # ESC menu (beyond crit/potency/luck/mastery)
    haste += 0.01 * getattr(build, "haste_points", 0)
    attack_speed += 0.02 * getattr(build, "attack_speed_points", 0)
    damage += 2.0 * getattr(build, "damage_points", 0)
    mana_flat += 20.0 * getattr(build, "mana_points", 0)
    pet_damage += 0.015 * getattr(build, "pet_damage_points", 0)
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
            auto_pct += item.auto_pct
            if item.double_attack_potency:
                attack_potency = 2.0
            damage_pct += item.damage_pct / 100.0
            mana_flat += item.mana
            luck += item_luck(item)  # stat-line luck only (shadow.item_luck)
            for raw in _HEALTH_LINE.findall(item.tip):
                health_flat += int(raw)
            for raw in _PET_LINE.findall(item.tip):
                pet_damage += int(raw) / 100.0
    if _has(build, GLYPH_FORTITUDE):
        strength += 4 + 2 * LEVEL
    if _has(build, GLYPH_SUPREMACY):
        mastery += 20
    if _has(build, GLYPH_ANIMOSITY):
        crit += 12
        rating += 0.15
    if _has(build, GLYPH_MINDHASTE):
        haste += 0.07
    # Battle Frenzy: fight-time proc in attack_procs
    if _has(build, GLYPH_UNSEALED) and not any(item.rawcode == GLYPH_UNSEALED for item in build.items):
        magic_add += 0.18
        phys_add += 0.18
    codes = {item.rawcode for item in build.items}
    if _has(build, TALENT_TREASURES):
        mastery += 10.0 + 8.0 * len(codes & RELICS)
    agility_speed = min(1.0, 0.004 * agility)
    attack_speed = attack_speed + agility_speed
    flat_cdr = 0.20 if _has(build, GLYPH_MINDHASTE) else 0.0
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
        "executes": [],
        "auto_pct": auto_pct,
        "attack_potency": attack_potency,
        "cd_temp": cd_temp,
        "flat_cdr": flat_cdr,
        "glass": 1.0 if _has(build, GLYPH_GLASS) or GLYPH_GLASS in codes else 0.0,
        "spellbinder": 1.0 if SPELLBINDER in codes else 0.0,
        "sulfuron": 1.0 if SULFURON_GLOVES in codes else 0.0,
        "galactic": 1.0 if GALACTIC_FURY in codes else 0.0,
        "fire_orb": 1.0 if FIRE_ORB in codes else 0.0,
        "aruzal": 1.0 if ARUZAL in codes else 0.0,
        "pet_damage": pet_damage,
        "motw": 1.0 if ITEM_MARK_OF_THE_WILD in codes else 0.0,
        "summon_fury": 0.50 if ITEM_REXXAR in codes else 0.0,
        "summon_speed": (0.25 if ITEM_PACKLEADER in codes else 0.0) + (0.15 if ITEM_HUNTMASTER in codes else 0.0),
        "skyfeather": 1.0 if ITEM_SKYFEATHER in codes else 0.0,
        "summon_crit": 25.0 if _has(build, GLYPH_BEASTFURY) or GLYPH_BEASTFURY in codes else 0.0,
        "summon_rating": 0.20 if ITEM_PREDAPLANT_THORN in codes else 0.0,
        "luck": luck,
        "mana_max": mana_max,
        "mana_regen": regen,
        "cast_stun_lock": cast_stun_lock,
        "hp": hp,
        **passive,
    }


def _cooldown(base: float, haste: float, stats: dict) -> float:
    return max(0.5, (base * stats["cd_temp"] - stats["flat_cdr"]) / (1.0 + haste))


# damage kinds
_ATTACK = 0  # IsDamageAttack: the auto attack, the passive Tidal Strike attack
_MAGIC = 2  # Magical Type spell
_PLAIN = 3  # untyped spell: the Fire Orb splash
_ENH = 4  # DAMAGE_TYPE_ENHANCED: armour only (the Sulfuras echo, Coastal Swing)

NAMES = ("Call of the Sea", "The One From Below", "Tail Slam", "Tidal Strike", "Serpentine Fury")
BASE_CD = (CALL_CD, OFB_CD, TAIL_CD, TIDAL_CD, SERP_CD)
COST = (CALL_MANA, OFB_MANA, TAIL_MANA, TIDAL_MANA, SERP_MANA)

# (Serpentine Fury cast / skipped, Call of the Sea recast on cooldown / once)
POLICIES = tuple((serp, recall) for serp in (True, False) for recall in (False, True))


def simulate(build: Build, targets: int = 5, spec: str = "myrmidon") -> Report:
    """Best of the policies (Serpentine Fury on / off, Call of the Sea recast on / off)."""
    best = None
    for policy in POLICIES:
        report = _simulate(build, targets, spec, policy)
        if best is None or report.dps > best.dps + 1e-9:
            best = report
    return best


def _simulate(build: Build, targets: int, spec: str, policy: tuple[bool, bool]) -> Report:
    use_serp, recall = policy
    if spec not in SPECS:
        raise ValueError(spec)
    if targets < 1:
        raise ValueError(targets)
    stats = stats_of(build)
    has = lambda code: _has(build, code)  # noqa: E731
    myrm = spec == "myrmidon"
    guard_spec = spec == "guardian"
    # GetHeroStatBJ is an integer
    strength, agi, intel = float(int(stats["str"])), float(int(stats["agi"])), float(int(stats["int"]))
    mastery = stats["mastery"]
    mana_max = stats["mana_max"]
    potency = stats["potency"]
    stored_crit = stats["crit"] + SERP_PASSIVE_CRIT  # CriticalStrike_Chance: every hit of the hero stores it
    pen = stats["armor_pen"]
    power = WHITE_BASE + 0.75 * strength + stats["damage"]  # DCS
    low_crit = stored_crit < 25.0
    tidal_low = (20.0 + 70.0 * RANK + 2.0 * strength) * (1.0 + agi / 5.0 / 100.0)
    tidal_high = 0.70 * ((20.0 + 80.0 * RANK) + 2.25 * strength * (1.0 + agi / 5.0 / 100.0))
    tidal_p = 7.0 + 1.0 * RANK + 0.05 * agi + 0.20 * float(int(stats["agi"]) - WHITE_AGI) + 0.35 * mastery
    summon_speed = stats["summon_speed"] + (TIDAL_AURA if has(TALENT_RISING) else 0.0)
    murloc_crit = stats["summon_crit"] + (10.0 if has(TALENT_ANGLER) else 0.0)
    ofb_crit = stats["summon_crit"] + (7.0 if stats["motw"] else 0.0)
    murloc_cap = MURLOC_MANA_MAX + (40.0 if stats["motw"] else 0.0)

    sources = Ledger({
        "Автоатака": 0.0,
        "Tidal Strike": 0.0,
        "Tidal Strike (доп. атака)": 0.0,
        "Tail Slam": 0.0,
        "Мурлоки": 0.0,
        "Amplify Damage": 0.0,
        "The One From Below": 0.0,
        "Magic Trident": 0.0,
        "Coastal Swing": 0.0,
        "Aspect of the Octopus": 0.0,
    })
    procs = attack_procs(build, stats, stats["luck"])
    actions: list[tuple[float, str]] = []
    mana = mana_max
    mana_time = 0.0
    sulfuras = Sulfuras() if _wears(build, "I0BR") else None
    cast_time = CAST_POINT + CAST_BACKSWING

    stun_until = -1.0  # Tail Slam BPSE on every target
    murgul_until = -1.0  # A079 on target 0
    fear_until = -1.0  # Fear From Below B02R
    serp_until = -1.0
    armed = False  # B009
    tail_bonus = 0.0  # TailSlam_BonusAtkDamage (Myrmidon)
    stacks = 0  # AmplifyDamage_Stacks
    angler = 0.0  # expected AspectAngler_Stacks
    ship = 0
    murlocs: list[dict] = []
    ofb_next, ofb_end, ofb_hits = 0.0, -1.0, 0
    proc_acc = 0.5  # unbiased dithers
    rising_acc = 0.5
    proc_sum, proc_n = 0.0, 0  # expected / dealt passive attacks

    def recover(now: float) -> None:
        nonlocal mana, mana_time
        if now > mana_time and mana < mana_max:
            mana = min(mana_max, mana + stats["mana_regen"] * (now - mana_time))
        mana_time = now

    def gain_mana(amount: float) -> None:
        nonlocal mana
        mana = min(mana_max, mana + amount)

    def pay(cost: float, now: float) -> bool:
        nonlocal mana
        recover(now)
        if mana < cost:
            return False
        mana -= cost
        gain_mana(cast_mana_back(cost, stats))
        return True

    def note_damage_mana(count: float) -> None:
        if stats["damage_mana_pct"]:
            gain_mana(stats["damage_mana_pct"] * mana_max * count)

    def armor_of(p: float, t: int, now: float) -> float:
        """The armour factor behind penetration p: Mur'gul - 2 on target 0."""
        return armor_taken(DUMMY_ARMOR - (MURGUL_ARMOR if t == 0 and now < murgul_until else 0.0) - p)

    def pressure(now: float) -> float:
        """Ocean Pressure: x 1.30 on stunned, x 1.10 on feared targets, every damage of the player but ENHANCED."""
        if not has(TALENT_PRESSURE):
            return 1.0
        if now < stun_until:
            return 1.30
        return 1.10 if now < fear_until else 1.0

    def hit(name: str, kind: int, raw: float, pot_scale: float, now: float, t: int, count: float, inc: float = 0.0,
            forced: bool = False) -> float:
        """Expected damage of one instance of the Tidewarrior on target t, added count times."""
        if now >= FIGHT:
            return 0.0
        if kind == _ENH:
            dealt = raw * armor_of(0.0, t, now)
            sources.add_exec(name, dealt * count, now, 1.0)
            return dealt
        amount = raw + potency * pot_scale
        if kind == _MAGIC:
            bonus = 1.0 + stats["magic_add"]
            if stats["sulfuron"]:
                bonus += 0.13 + 0.25 * target_hp(now)
            if stats["spellbinder"]:
                bonus += 0.05 + 0.005 * mastery
            amount *= bonus
        elif kind == _ATTACK:
            amount *= 1.0 + inc + (0.18 if stats["aruzal"] and target_hp(now) <= 0.25 else 0.0)
        if stats["glass"]:
            amount *= 1.15
        amount *= pressure(now)
        if forced:
            amount *= 2.0 + stats["rating"]
        elif kind == _ATTACK or (kind == _MAGIC and stats["spell_crit"]):
            mult = (2.0 if kind == _ATTACK else stats["spell_mult"]) + stats["rating"]
            c = max(0.0, min(100.0, stored_crit)) / 100.0
            amount *= 1.0 + c * (mult - 1.0)
        dealt = amount * armor_of(pen if kind == _ATTACK else 0.0, t, now)
        sources.add_exec(name, dealt * count, now, 1.0)
        note_damage_mana(count)
        return dealt

    def summon_hit(name: str, raw: float, now: float, t: int, *, attack: bool, chance: float, unit: dict | None) -> float:
        """A summon's damage: Potency (Predaplant Thorn x 2 on attacks), Pet Damage, the owner's DamageIncrease entries."""
        if now >= FIGHT:
            return 0.0
        amount = raw + potency * (stats["attack_potency"] if attack else 1.0)
        amount *= 1.0 + stats["pet_damage"]
        pool = 1.0
        if stats["motw"]:
            pool += 0.18
        if attack:
            pool += stats["summon_fury"]
        amount *= pool
        if stats["glass"]:
            amount *= 1.15
        amount *= pressure(now)
        if attack:
            c = max(0.0, min(100.0, chance)) / 100.0
            amount *= 1.0 + c * (1.0 + stats["summon_rating"])
        # Guardian: the player's units ignore 4 armour of feared targets, attacks only (ArmorDamage_Increase)
        dealt = amount * armor_of(GUARDIAN_PEN if attack and guard_spec and now < fear_until else 0.0, t, now)
        sources.add_exec(name, dealt, now, 1.0)
        if stats["skyfeather"]:
            recover(now)
            gain_mana(0.01 * dealt * (1.0 + 0.01 * (mana_max / 25.0)))
            if unit is not None:
                unit["mana"] = min(murloc_cap, unit["mana"] + 0.0015 * mana_max)
        return dealt

    def cleave(dealt: float, now: float) -> None:
        """Coastal Swing: the hero's ENHANCED share of the attack's damage on every other target."""
        if has(TALENT_COASTAL):
            for t in range(1, targets):
                hit("Coastal Swing", _ENH, COASTAL_RATIO * dealt, 0.0, now, t, 1.0)
            if targets > 1:
                note_damage_mana(float(targets - 1))

    def item_effects(now: float) -> None:
        """Item effects of an attack (IsDamageAttack)."""
        recover(now)
        gain_mana(attack_mana_gain(stats))
        if stats["fire_orb"]:
            for t in range(targets):
                hit("Всплеск огня", _PLAIN, 20.0 + 0.35 * stats["str"], 1.0, now, t, 1.0)
        if sulfuras is not None:
            if sulfuras.attack():
                for t in range(targets):
                    hit("Sulfuras", _MAGIC, stats["str"], 1.0, now, t, 1.0)
            hit("Sulfuras (удар)", _ENH, power * sulfuras_echo_chance(stats["luck"]), 0.0, now, 0, 1.0)

    def attack(now: float, name: str, scale: float, passive: bool) -> None:
        """One attack of the Tidewarrior on target 0; what its handlers deal lands after it (DamageEngine queue)."""
        nonlocal armed, tail_bonus, stacks, ship, proc_acc, rising_acc, proc_sum, proc_n
        # PreDamage_Heroes: the passive Tidal Strike (never off its own attack), Tidal Strike, Amplify Damage
        extra = False
        if passive:
            chance = tidal_p + (5.0 if now < fear_until else 0.0)
            proc_acc += max(0.0, min(1.0, chance / 100.0))
            proc_sum += max(0.0, min(1.0, chance / 100.0))
            if proc_acc >= 1.0 - 1e-9:
                proc_acc -= 1.0
                extra = True
                proc_n += 1
        strike = armed
        armed = False
        if stacks < MAX_STACKS:
            stacks += 1
            if has(TALENT_RISING) and stacks < MAX_STACKS:
                rising_acc += 0.35
                if rising_acc >= 1.0 - 1e-9:
                    rising_acc -= 1.0
                    stacks += 1
        # PreDamage_Increase: Tidal Strike at 25%+ crit, the Tail Slam bonus, Shipwrecker
        raw = power
        if strike and not low_crit:
            raw += tidal_high
            if has(TALENT_RISING):
                stacks = min(MAX_STACKS, stacks + 2)
        raw += tail_bonus
        tail_bonus = 0.0
        inc, forced = 0.0, False
        if has(TALENT_SHIPWRECKER):
            ship += 1
            if ship == 5:
                ship = 0
                inc, forced = 0.01 * stored_crit, True
        dealt = hit(name, _ATTACK, raw, stats["attack_potency"], now, 0, scale, inc, forced)
        if strike and low_crit:
            hit("Tidal Strike", _MAGIC, tidal_low, 1.0, now, 0, 1.0)
        if has(TALENT_MAGIC_TRIDENT):
            hit("Magic Trident", _MAGIC, 15.0 + 0.20 * strength + 0.05 * mana_max, 1.0, now, 0, 1.0)
        cleave(dealt * scale, now)
        item_effects(now)
        procs.on_attack(now, 100.0 if forced else stored_crit)
        if extra:
            attack(now, "Tidal Strike (доп. атака)", 1.0, False)

    def murloc_attack(now: float, m: dict) -> None:
        nonlocal stacks, angler, murgul_until
        # PreDamage_Heroes: Amplify Damage and the Octopus land after the attack
        amplify = stacks >= 2
        if amplify:
            stacks -= 2
        chance = murloc_crit + (HUNTER_CRIT if now < m["hunter"] else 0.0)
        dealt = summon_hit("Мурлоки", m["raw"], now, 0, attack=True, chance=chance, unit=m)
        if m["murgul"]:
            murgul_until = now + MURGUL_DUR
        if has(TALENT_ANGLER):
            angler = min(8.0, angler + max(0.0, min(100.0, chance)) / 100.0)
        if amplify:
            summon_hit("Amplify Damage", (20.0 + 25.0 * RANK) + (0.25 * power + 0.20 * strength), now, 0, attack=False,
                       chance=0.0, unit=m)
        if has(TALENT_OCTOPUS):  # ASSUMPTION: the training dummy has no mana (no x 1.5)
            summon_hit("Aspect of the Octopus", 4.0 + (0.30 * agi + 0.30 * intel), now, 0, attack=False, chance=0.0, unit=m)
        cleave(dealt, now)

    def murloc_tick(m: dict, now: float) -> None:
        if now > m["mana_time"]:
            m["mana"] = min(murloc_cap, m["mana"] + MURLOC_REGEN * (now - m["mana_time"]))
        m["mana_time"] = now
        # ASSUMPTION: the player keeps Sea Hunter up on each murloc that has it (manual cast, self).
        if m["hunts"] and m["hunter"] <= now and m["ready"] <= now and m["mana"] >= HUNTER_MANA:
            m["mana"] -= HUNTER_MANA
            m["hunter"] = now + HUNTER_DUR
            m["ready"] = now + HUNTER_CD

    def attack_interval(now: float) -> float:
        swing = SWING * (1.20 if stats["galactic"] else 1.0)
        if myrm:
            swing *= 0.95
        speed = stats["attack_speed"] + procs.bonus(now)
        if has(TALENT_RISING):
            speed += TIDAL_AURA
        if now < serp_until:
            speed += 0.25 + (0.15 if myrm else 0.0)
        speed += 0.04 * angler
        if has(TALENT_STORM):
            speed += (1.0 - target_hp(now)) / 5.0
        speed = min(4.0, max(-0.8, speed))
        return swing / (1.0 + speed)

    nxt = [0.0] * 5
    next_attack = 0.0
    busy = 0.0
    clock = 0.0
    far = FIGHT * 10.0
    guard = 0
    while True:
        guard += 1
        if guard > 400000:
            break
        attack_at = max(next_attack, busy, clock)
        cast_at = far
        choice = -1
        for b in range(5):
            if (b == 0 and murlocs and not recall) or (b == 3 and armed) or (b == 4 and not use_serp):
                continue
            ready = max(nxt[b], busy, clock)
            if ready < cast_at - 1e-9:
                cast_at, choice = ready, b
        unit_at, unit = far, None
        for m in murlocs:
            if m["next"] < unit_at:
                unit_at, unit = m["next"], m
        ofb_at = ofb_next if ofb_next < ofb_end else far
        moment = min(attack_at, cast_at, unit_at, ofb_at)
        if moment >= FIGHT:
            break
        clock = moment
        if unit is not None and moment == unit_at:
            murloc_tick(unit, moment)
            murloc_attack(moment, unit)
            unit["next"] = moment + unit["swing"] / (1.0 + summon_speed)
            continue
        if moment == ofb_at:
            # ASSUMPTION: every Phoenix Fire copy fires once per second, spread over the pack.
            for k in range(OFB_FIRES):
                summon_hit("The One From Below", 3.0 + 0.15 * power, moment, (ofb_hits + k) % targets, attack=True,
                           chance=ofb_crit, unit=None)
            ofb_hits += OFB_FIRES
            ofb_next = moment + 1.0
            continue
        if choice >= 0 and cast_at <= attack_at:
            if not pay(COST[choice], moment):
                nxt[choice] = moment + 0.25
                continue
            hit_at = moment + CAST_POINT
            actions.append((moment, NAMES[choice]))
            busy = moment + cast_time + stats["cast_stun_lock"] + (CHANNEL if choice <= 1 else 0.0)
            if sulfuras is not None:
                sulfuras.cast()
            if choice == 0:
                raw = MURLOC_BASE + int(0.30 * power)
                murlocs[:] = [
                    {"raw": raw, "next": hit_at, "murgul": first and has(TALENT_EVOLUTION),
                     "swing": MURGUL_SWING if first and has(TALENT_EVOLUTION) else MURLOC_SWING,
                     "mana": murloc_cap, "mana_time": hit_at, "hunter": -1.0, "ready": hit_at,
                     "hunts": first or not has(TALENT_GORLOC)}
                    for first in (True, False)
                ]
            elif choice == 1:
                life = OFB_LIFE_GUARDIAN if guard_spec else OFB_LIFE
                ofb_next, ofb_end, ofb_hits = hit_at, hit_at + life, 0
                fear_until = hit_at + life  # ASSUMPTION: the whole pack stands inside the 300 aura.
            elif choice == 2:
                # ASSUMPTION: the whole pack stands within 250 of the hero.
                for t in range(targets):
                    hit("Tail Slam", _MAGIC, 20.0 + (1.40 * power + 0.60 * strength), 1.0, hit_at, t, 1.0)
                stun_until = hit_at + TAIL_STUN
                if myrm:
                    tail_bonus = 25.0 + 10.0 * LEVEL
                elif stacks < MAX_STACKS:
                    stacks = MAX_STACKS if stacks >= 4 else stacks + 4
            elif choice == 3:
                armed = True  # B009 4 s: always consumed by the next attack
            else:
                serp_until = hit_at + SERP_DUR
            nxt[choice] = moment + _cooldown(BASE_CD[choice], stats["haste"], stats)
            next_attack = max(next_attack, busy)
            continue
        attack(moment, "Автоатака", stats["auto_pct"], True)
        next_attack = moment + attack_interval(moment)

    if proc_n:  # the dither deals whole attacks: scale them to the expected number
        sources["Tidal Strike (доп. атака)"] = sources["Tidal Strike (доп. атака)"] * (proc_sum / proc_n)
    total = sum(sources.values())
    recover(FIGHT)
    mana_left = 0.0 if mana_max <= 0 else 100.0 * mana / mana_max
    return attach(Report(build, total / FIGHT, total, sources, actions, stats, targets, mana_left=mana_left))


def best_points(build: Build, targets: int, spec: str) -> tuple[float, dict[str, int]]:
    from sunken_sim.esc import apply_points, greedy_points, points_payload

    def score(pts: dict) -> float:
        trial = apply_points(build, pts)
        report = simulate(trial, targets, spec)
        return report.dps

    dps, pts = greedy_points(score)
    return dps, points_payload(pts)
