"""Siren fight for Sunken City (map 2.5.2c triggers, 2026-12-23 rework; docs/siren.md).

Unit N03T: strength 9 + 0.9, agility 26 + 2.6, intellect 15 + 1.5 per level; white hit 27 + 1d1 = 28 plus 0.75 x AGI
(DCS); attack cooldown 1.7, pierce, ranged. Primary AGI. Ability rank 1. Spec level on A0JW: 1 Sharpshooter,
2 Watershaper, 3 Seagrace.

Damage kinds: attacks (the auto attack and the Siren's pierce hit behind every Mirror Image attack, NextDamageIsAttack)
take crit and the item penetration and run every on-attack effect; the spells (Tidal Shot, Crushing Wave, Liquid Arrows,
Stone Gaze) are ATTACK_TYPE_NORMAL (Spells) Magical Type: MagicalType_Bonus, no penetration, crit only with a spell-crit
item. Summons (Sea Elementals, the image, the Snake Bite dummy): Potency, Pet Damage, the DamageIncrease entries read by
the owner, Glass Cannon, the summon crit on attacks. Healing, crowd control and ally-only effects are not scored.
"""

from __future__ import annotations

import re

from sunken_sim.attack_procs import from_stats as attack_procs
from sunken_sim.expiry_buff import _Buff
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

BASE_STR = int(9 + (LEVEL - 1) * 0.9)
BASE_AGI = int(26 + (LEVEL - 1) * 2.6)
BASE_INT = int(15 + (LEVEL - 1) * 1.5)
WHITE_BASE = 28.0
SWING = 1.70
BASE_MANA = 120.0
BASE_HP = 230.0

SPECS = ("sharpshooter", "watershaper", "seagrace")
HERO_CLASS = "Siren"
RANK = 1

TALENT_SEAFLURRY = "I0M9"
TALENT_ELEMENTAL_SHOT = "I0MV"
TALENT_GORGON = "I0OV"
TALENT_HEALING_WATERS = "I0OY"
TALENT_SNAKE_BITE = "I0MU"
TALENT_REFLECTION = "I0N1"
TALENT_SOOTHING = "I0OW"
TALENT_NEPTULON = "I0MX"
TALENT_CORAL = "I08G"
TALENT_LIQUID_FUEL = "I0MW"
TALENT_EMPOWERED = "I0MZ"
TALENT_CONJURE = "I0OX"
TALENT_FLOW = "I0MY"
TALENT_STRING = "I0N0"
TALENT_VIPER = "I0OZ"
TALENT_ICY_QUIVER = "I0AQ"
TALENT_WATERLORD = "I08F"
TALENT_ALLURING = "I08H"
TALENT_NEXT_PAGE = "I0MD"
TALENT_PREV_PAGE = "I0MC"

TALENTS = {
    TALENT_SEAFLURRY: "Seaflurry",
    TALENT_ELEMENTAL_SHOT: "Elemental Shot",
    TALENT_GORGON: "Sight of the Gorgon",
    TALENT_HEALING_WATERS: "Healing Waters",
    TALENT_SNAKE_BITE: "Snake Bite",
    TALENT_REFLECTION: "Reflection",
    TALENT_SOOTHING: "Soothing Melody",
    TALENT_NEPTULON: "Gift of Neptulon",
    TALENT_CORAL: "Coral Arrowheads",
    TALENT_LIQUID_FUEL: "Liquid Fuel",
    TALENT_EMPOWERED: "Empowered Shot",
    TALENT_CONJURE: "Conjure Elemental",
    TALENT_FLOW: "Flow of the Ocean",
    TALENT_STRING: "Enchanted String",
    TALENT_VIPER: "Viper Sting",
    TALENT_ICY_QUIVER: "Icy Quiver",
    TALENT_WATERLORD: "Hydraxian Waterlord",
    TALENT_ALLURING: "Alluring Voice",
}

# Heal (Healing Waters), ally-only attack speed (Flow of the Ocean: the AS hook needs A0QG, which
# elementals and images lack), crowd control (Alluring Voice); pages are UI only.
IGNORED_TALENTS = frozenset({
    TALENT_HEALING_WATERS, TALENT_FLOW, TALENT_ALLURING, TALENT_NEXT_PAGE, TALENT_PREV_PAGE,
})

TIDAL_CD, TIDAL_MANA = 5.0, 15.0  # A0ER
TIDAL_DELAY = 525.0 / 1300.0  # thunderbolt A0O5: missile speed 1300 over the 525 attack range
SONG_CD, SONG_MANA = 10.0, 10.0  # A0OS
ELEMENTAL_CD, ELEMENTAL_MANA = 10.0, 25.0  # A051
ELEMENTAL_LIFE = 10.0
GAZE_CD, GAZE_MANA = 15.0, 30.0  # A0JQ
MIRROR_CD = 25.0  # A0N7 L1, no mana
MIRROR_LIFE = 15.0
MIRROR_SWING = 2.25  # e00M ua1c
BOUNCE = (1.0, 0.65, 0.65 * 0.65)  # n03U / n03H udl1 0.35
GOLDEN = 0.6180339887498949  # low-discrepancy pick of Elemental Shot's random victim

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
ITEM_REXXAR = "I04A"  # A0PP -> B049: summon attacks + 0.50 DamageIncrease
ITEM_PACKLEADER = "I0GQ"  # A0OW: summons + 25% attack speed
ITEM_HUNTMASTER = "I0NL"  # summons + 15% attack speed
ITEM_SKYFEATHER = "I0T2"  # summon damage restores the hero's mana and the summon's mana
ITEM_VEST = "I0RE"
ITEM_BOW = "I0RD"
ITEM_BAND = "I0RG"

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
        if first and bonus.get("primary") and not item.agility and not item.all_stats:
            agility += bonus["primary"]
        elif not first:
            agility += bonus.get("primary", 0)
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
        agility += 4 + 2 * LEVEL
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
    agility_speed = min(1.0, 0.004 * agility)
    attack_speed = attack_speed + agility_speed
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
        "vest": 1.0 if ITEM_VEST in codes else 0.0,
        "bow": 1.0 if ITEM_BOW in codes else 0.0,
        "band": 1.0 if ITEM_BAND in codes else 0.0,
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


def _cooldown(base: float, haste: float, stats: dict, flat: float = 0.0) -> float:
    return max(0.5, (base * stats["cd_temp"] - stats["flat_cdr"] - flat) / (1.0 + haste))


def _chance(value: float) -> float:
    return max(0.0, min(1.0, value))


# damage kinds
_ATTACK = 0  # IsDamageAttack: the auto attack, the Siren's pierce hit behind an image attack
_MAGIC = 2   # Magical Type spell
_PLAIN = 3   # untyped spell: the Fire Orb splash
_ENH = 4     # DAMAGE_TYPE_ENHANCED: armor only (the Sulfuras echo)

# (Liquid Arrows toggle on / off, Song of the Siren cast / skipped)
POLICIES = tuple((la, song) for la in (False, True) for song in (True, False))


def simulate(build: Build, targets: int = 5, spec: str = "sharpshooter") -> Report:
    """Best of the policies (Liquid Arrows on / off, Song on / off)."""
    best = None
    for policy in POLICIES:
        report = _simulate(build, targets, spec, policy)
        if best is None or report.dps > best.dps + 1e-9:
            best = report
    return best


def _simulate(build: Build, targets: int, spec: str, policy: tuple[bool, bool]) -> Report:
    use_la, use_song = policy
    if spec not in SPECS:
        raise ValueError(spec)
    if targets < 1:
        raise ValueError(targets)
    stats = stats_of(build)
    has = lambda code: _has(build, code)  # noqa: E731
    luck_mult = 1.0 + stats["luck"]
    sharp = spec == "sharpshooter"
    shaper = spec == "watershaper"
    grace = spec == "seagrace"
    intel, agi, mastery = stats["int"], stats["agi"], stats["mastery"]
    mana_max = stats["mana_max"]
    potency = stats["potency"]
    reflection = 1.25 if (has(TALENT_REFLECTION) or stats["band"]) else 1.0  # Siren_Periodic
    mirror_part = 0.75 if has(TALENT_REFLECTION) else 0.50  # B08S on the Siren: attack speed, mana
    fletcher_dur = 6.0 if has(TALENT_STRING) else 3.5
    song_dur = 8.0 if has(TALENT_SOOTHING) else 6.0
    song_as = 0.10 + 0.05 * RANK
    song_mana = (1.0 * RANK + 0.005 * mana_max) * (1.5 if has(TALENT_SOOTHING) else 1.0)
    icy_flat = (0.005 if grace else 0.01) * mana_max if has(TALENT_ICY_QUIVER) else 0.0
    neptulon = (10.0 + 0.20 * intel) if has(TALENT_NEPTULON) else 0.0
    core_gain = 3.0 + (1.0 if has(TALENT_LIQUID_FUEL) else 0.0)
    core_share = _chance((stats["summon_crit"] + neptulon) / 100.0) if has(TALENT_NEPTULON) else 0.0
    la_cost = 0.0 if has(TALENT_VIPER) else 1.0 + 1.0 * RANK  # Viper Sting: the target pays (dummies have no mana)
    wave_p = _chance(0.25 * luck_mult)
    snake_p = _chance(0.25 * luck_mult)
    bow_p = _chance(0.10 * luck_mult)
    pen = stats["armor_pen"]
    # attacks take the item penetration; Snake Bite's faerie fire B06F - 2 armor on the Siren's target
    taken = (armor_taken(DUMMY_ARMOR - pen), 0.0, armor_taken(DUMMY_ARMOR), armor_taken(DUMMY_ARMOR), armor_taken(DUMMY_ARMOR))
    taken2 = (armor_taken(DUMMY_ARMOR - 2.0 - pen), 0.0, armor_taken(DUMMY_ARMOR - 2.0), armor_taken(DUMMY_ARMOR - 2.0),
              armor_taken(DUMMY_ARMOR - 2.0))
    power = WHITE_BASE + 0.75 * agi + stats["damage"]  # DCS

    sources = Ledger({
        "Автоатака": 0.0,
        "Tidal Shot": 0.0,
        "Crushing Wave": 0.0,
        "Liquid Arrows": 0.0,
        "Stone Gaze": 0.0,
        "Sea Elemental": 0.0,
        "Mirror Image": 0.0,
        "Mirror Image (Siren)": 0.0,
        "Snake Bite": 0.0,
        "Всплеск огня": 0.0,
    })
    procs = attack_procs(build, stats, stats["luck"])
    actions: list[tuple[float, str]] = []
    mana = mana_max
    mana_time = 0.0
    sulfuras = Sulfuras() if _wears(build, "I0BR") else None
    cast_time = CAST_POINT + CAST_BACKSWING

    chill_until = [-1.0] * targets
    snake = _Buff()
    armed = False  # B05F
    fletcher_until = -1.0  # B058
    song_until = -1.0  # B04R on the Siren
    mirror_song_until = -1.0  # B08S on the Siren
    elementals: list[dict] = []
    mirror: dict | None = None
    pending: list[tuple[float, bool]] = []  # Tidal Shot missiles in flight (landing order)
    la_count = 0
    bow_acc = 0.5  # unbiased dither
    victims = 0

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

    def armor_of(kind: int, t: int, now: float) -> float:
        if t == 0:
            w = snake.mass(now)
            if w > 0.0:
                return (1.0 - w) * taken[kind] + w * taken2[kind]
        return taken[kind]

    def icy(t: int, now: float) -> float:
        return icy_flat if now <= chill_until[t] else 0.0

    def hit(name: str, kind: int, raw: float, pot_scale: float, now: float, t: int, count: float) -> float:
        """Expected damage of one instance of the Siren on target t, added count times."""
        if now >= FIGHT:
            return 0.0  # a cast in the last 0.15 s lands after the fight
        if kind == _ENH:
            dealt = raw * armor_of(kind, t, now)
            sources.add_exec(name, dealt * count, now, 1.0)
            return dealt
        amount = raw + potency * pot_scale + icy(t, now)
        if kind == _MAGIC:
            bonus = 1.0 + stats["magic_add"]
            if stats["sulfuron"]:
                bonus += 0.13 + 0.25 * target_hp(now)
            if stats["spellbinder"]:
                bonus += 0.05 + 0.005 * mastery
            amount *= bonus
        elif kind == _ATTACK and stats["aruzal"] and target_hp(now) <= 0.25:
            amount *= 1.18
        if stats["glass"]:
            amount *= 1.15
        mult = 0.0
        if kind == _ATTACK:
            mult = 2.0 + stats["rating"]
        elif kind == _MAGIC and stats["spell_crit"]:
            mult = stats["spell_mult"] + stats["rating"]
        if mult > 0.0:
            chance = stats["crit"]
            if has(TALENT_CORAL) and now < fletcher_until:
                chance += 10.0
                mult += 0.18
            c = max(0.0, min(100.0, chance)) / 100.0
            amount *= 1.0 + c * (mult - 1.0)
        dealt = amount * armor_of(kind, t, now)
        sources.add_exec(name, dealt * count, now, 1.0)
        note_damage_mana(count)
        return dealt

    def summon_hit(name: str, raw: float, now: float, t: int, *, attack: bool, chance: float, inc: float,
                   count: float, unit: dict | None) -> float:
        """A summon's damage: Potency (Predaplant Thorn x 2 on attacks), Pet Damage, the owner's DamageIncrease entries."""
        amount = raw + potency * (stats["attack_potency"] if attack else 1.0) + icy(t, now)
        amount *= 1.0 + stats["pet_damage"]
        pool = 1.0 + inc
        if stats["motw"]:
            pool += 0.18
        if attack:
            pool += stats["summon_fury"]
        amount *= pool
        if stats["glass"]:
            amount *= 1.15
        if attack:
            c = max(0.0, min(100.0, chance)) / 100.0
            amount *= 1.0 + c * (1.0 + stats["summon_rating"])
        dealt = amount * armor_of(_PLAIN, t, now)
        sources.add_exec(name, dealt * count, now, 1.0)
        if stats["skyfeather"] and unit is not None:
            recover(now)
            gain_mana(0.01 * dealt * (1.0 + 0.01 * (mana_max / 25.0)) * count)
            if "mana" in unit:
                unit["mana"] = min(unit["cap"], unit["mana"] + 0.0015 * mana_max * count)
        return dealt

    def liquid_arrows(now: float, t: int, elemental: bool) -> None:
        nonlocal mana
        cost = la_cost * (0.40 if elemental else 1.0)
        if cost > 0.0:
            recover(now)
            if mana < cost:
                return
            mana -= cost
        if has(TALENT_ICY_QUIVER) and now < fletcher_until:
            chill_until[t] = max(chill_until[t], now + 4.0)
        if grace:
            return  # Seagrace: 60% of the damage as healing
        raw = 10.0 + 10.0 * RANK + 0.40 * agi + 0.40 * intel
        if now < fletcher_until:
            raw *= 1.0 + ((0.40 if has(TALENT_SEAFLURRY) else 0.10) + 0.05 * RANK)
        if elemental:
            raw *= 0.40
        hit("Liquid Arrows", _MAGIC, raw, 1.0, now, t, 1.0)

    def siren_attack(now: float, raw: float, name: str, scale: float) -> None:
        """An attack of the Siren on target 0 (auto attack or image pierce hit) with every on-attack effect."""
        nonlocal armed, bow_acc
        # PreDamage_Heroes: Tidal Shot, Liquid Arrows, Snake Bite
        if armed:
            armed = False
            pending.append((now + TIDAL_DELAY, False))
            if sharp and mirror is not None and now < mirror["end"]:
                pending.append((now + TIDAL_DELAY, True))
        elif stats["bow"]:
            bow_acc += bow_p
            if bow_acc >= 1.0 - 1e-9:
                bow_acc -= 1.0
                pending.append((now + TIDAL_DELAY, False))
        if use_la:
            liquid_arrows(now, 0, False)
        if has(TALENT_SNAKE_BITE):
            summon_hit("Snake Bite", 30.0 + 0.50 * agi + 1.50 * power, now, 0, attack=False, chance=0.0, inc=0.0,
                       count=snake_p, unit=None)
            snake.maybe(now, 4.0, snake_p, snake_p)
        chance = stats["crit"] + (10.0 if has(TALENT_CORAL) and now < fletcher_until else 0.0)
        hit(name, _ATTACK, raw, stats["attack_potency"], now, 0, scale)
        # item effects of an attack (IsDamageAttack, code attacks too)
        recover(now)
        gain_mana(attack_mana_gain(stats))
        if stats["fire_orb"]:
            for t in range(targets):
                hit("Всплеск огня", _PLAIN, 20.0 + 0.35 * agi, 1.0, now, t, 1.0)
        if sulfuras is not None:
            if sulfuras.attack():
                for t in range(targets):
                    hit("Sulfuras", _MAGIC, agi, 1.0, now, t, 1.0)
            hit("Sulfuras (удар)", _ENH, power * sulfuras_echo_chance(stats["luck"]), 0.0, now, 0, 1.0)
        procs.on_attack(now, chance)

    def spawn_elemental(now: float, life: float, waterlord: bool) -> None:
        cap = 100.0 + (40.0 if stats["motw"] else 0.0) + (5.0 + mastery if shaper else 0.0) + (25.0 if stats["vest"] else 0.0)
        elementals.append({
            "next": now, "end": now + life, "mana": 15.0 if stats["vest"] else 0.0, "cap": cap,
            "swing": 1.0 if waterlord else 1.3, "hits": 3 if waterlord else 2, "song": -1.0, "msong": -1.0,
        })

    def summon_interval(now: float, swing: float, unit: dict) -> float:
        """Attack_Speed_Tooltip of a summon: item entries; the songs only with Flow of the Ocean."""
        speed = stats["summon_speed"]
        if has(TALENT_FLOW):
            if now < unit["song"]:
                speed += song_as
            if now < unit["msong"]:
                speed += mirror_part * song_as
        return swing / (1.0 + speed)

    def tidal_shot(now: float, copy: bool) -> None:
        nonlocal fletcher_until, victims
        recover(now)
        raw = 80.0 * RANK + 2.0 * agi
        if has(TALENT_EMPOWERED):
            raw += 0.40 * mana
        if sharp:
            raw *= 1.0 + (0.10 + 0.01 * mastery)
        if copy:
            raw *= 0.30 * reflection
        if has(TALENT_CONJURE) and sum(1 for e in elementals if e["end"] > now) < 3:
            spawn_elemental(now, (ELEMENTAL_LIFE + (4.0 if has(TALENT_LIQUID_FUEL) else 0.0)) / 2.0, False)
        if has(TALENT_ELEMENTAL_SHOT):
            live = [e for e in elementals if e["end"] > now]
            if live:
                # a random elemental dies: low-discrepancy pick instead of a die roll
                x = 0.5 + victims * GOLDEN
                victims += 1
                live[int((x - int(x)) * len(live))]["end"] = now
                raw *= 1.35
        hit("Tidal Shot", _MAGIC, raw, 1.0, now, 0, 1.0)
        fletcher_until = now + fletcher_dur
        if sharp:
            for t in range(targets):
                hit("Crushing Wave", _MAGIC, 0.40 * raw, 1.0, now, t, wave_p)

    def elemental_attack(now: float, e: dict) -> None:
        nonlocal la_count
        raw = 11.0 + 1.0 + int(0.15 * power)  # ua1b 11 + 1d1 + R2I(0.15 DCS)
        for k in range(min(e["hits"], targets)):
            if use_la:
                la_count += 1
                if la_count == 3:
                    la_count = 0
                    liquid_arrows(now, k, True)
            summon_hit("Sea Elemental", raw * BOUNCE[k], now, k, attack=True, chance=stats["summon_crit"] + neptulon,
                       inc=0.005 * e["mana"], count=1.0, unit=e)
            e["mana"] = min(e["cap"], e["mana"] + core_gain * (1.0 + core_share))

    def attack_interval(now: float) -> float:
        swing = SWING * (1.20 if stats["galactic"] else 1.0)
        if has(TALENT_STRING) and now < fletcher_until:
            swing *= 0.88  # AS_Base_Reduction
        speed = stats["attack_speed"] + procs.bonus(now)
        if now < song_until:
            speed += song_as
        if now < mirror_song_until:
            speed += mirror_part * song_as
        speed = min(4.0, max(-0.8, speed))
        return swing / (1.0 + speed)

    names = ("Mirror Image", "Sea Elemental", "Tidal Shot", "Song of the Siren", "Stone Gaze")
    base_cd = (MIRROR_CD, ELEMENTAL_CD, TIDAL_CD, SONG_CD, GAZE_CD)
    cost = (0.0, ELEMENTAL_MANA, TIDAL_MANA, SONG_MANA, GAZE_MANA)
    nxt = [0.0] * 5
    next_attack = 0.0
    tick_next = 1.0
    busy = 0.0
    clock = 0.0
    guard = 0
    far = FIGHT * 10.0
    while True:
        guard += 1
        if guard > 400000:
            break
        attack_at = max(next_attack, busy, clock)
        cast_at = far
        choice = -1
        for b in range(5):
            if (b == 2 and armed) or (b == 3 and not use_song):
                continue
            ready = max(nxt[b], busy, clock)
            if ready < cast_at - 1e-9:
                cast_at, choice = ready, b
        elementals[:] = [e for e in elementals if e["end"] > clock]
        pending_at = pending[0][0] if pending else far
        unit_at, unit = far, None
        for e in elementals:
            if e["next"] < e["end"] and e["next"] < unit_at:
                unit_at, unit = e["next"], e
        mirror_at = mirror["next"] if mirror is not None and mirror["next"] < mirror["end"] else far
        moment = min(attack_at, cast_at, pending_at, unit_at, mirror_at, tick_next)
        if moment >= FIGHT:
            break
        clock = moment
        if moment == pending_at:
            _when, copy = pending.pop(0)
            tidal_shot(moment, copy)
            continue
        if moment == tick_next:
            # the Siren's Mana_Regen stat pays 80% per second (0.2 every 0.25 s), Siren_Periodic the elementals in full
            recover(moment)
            if moment < song_until:
                gain_mana(0.80 * song_mana)
            if moment < mirror_song_until:
                gain_mana(0.80 * mirror_part * song_mana)
            for e in elementals:
                add = song_mana if moment < e["song"] else 0.0
                if moment < e["msong"]:
                    add += 0.50 * reflection * song_mana
                e["mana"] = min(e["cap"], e["mana"] + add)
            tick_next = moment + 1.0
            continue
        if unit is not None and moment == unit_at:
            elemental_attack(moment, unit)
            unit["next"] = moment + summon_interval(moment, unit["swing"], unit)
            continue
        if moment == mirror_at:
            # PreDamage_Heroes: the Siren's pierce hit (0.5 DCS, NextDamageIsAttack) comes before the image's own damage
            siren_attack(moment, 0.5 * power, "Mirror Image (Siren)", 1.0)
            summon_hit("Mirror Image", int(0.5 * power) + 1.0, moment, 0, attack=True,
                       chance=stats["summon_crit"] + (7.0 if stats["motw"] else 0.0), inc=0.0, count=1.0, unit=mirror)
            mirror["next"] = moment + summon_interval(moment, MIRROR_SWING, mirror)
            continue
        if choice >= 0 and cast_at <= attack_at:
            if not pay(cost[choice], moment):
                nxt[choice] = moment + 0.25
                continue
            hit_at = moment + CAST_POINT
            actions.append((moment, names[choice]))
            busy = moment + cast_time + stats["cast_stun_lock"]
            if sulfuras is not None:
                sulfuras.cast()
            image = mirror is not None and hit_at < mirror["end"]
            flat = 0.0
            if choice == 0:
                mirror = {"next": hit_at, "end": hit_at + MIRROR_LIFE + (3.0 if has(TALENT_REFLECTION) else 0.0),
                          "song": -1.0, "msong": -1.0}
            elif choice == 1:
                life = ELEMENTAL_LIFE + (4.0 if has(TALENT_LIQUID_FUEL) else 0.0)
                spawn_elemental(hit_at, life, has(TALENT_WATERLORD))
                if shaper:
                    spawn_elemental(hit_at, life, False)
                    if image:
                        for _ in range(2):
                            spawn_elemental(hit_at, life * (0.40 * reflection), False)
            elif choice == 2:
                armed = True
            elif choice == 3:
                song_until = hit_at + song_dur
                if grace and image:
                    mirror_song_until = hit_at + song_dur
                for u in [*elementals, *([mirror] if image else [])]:
                    u["song"] = song_until
                    if grace and image:
                        u["msong"] = song_until
            else:
                flat = 3.0 if has(TALENT_GORGON) else 0.0
                for t in range(targets):
                    hit("Stone Gaze", _MAGIC, 90.0 + 1.45 * agi + 2.40 * intel, 1.0, hit_at, t, 1.0)
            nxt[choice] = moment + _cooldown(base_cd[choice], stats["haste"], stats, flat)
            next_attack = max(next_attack, busy)
            continue
        siren_attack(moment, power, "Автоатака", stats["auto_pct"])
        next_attack = moment + attack_interval(moment)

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
