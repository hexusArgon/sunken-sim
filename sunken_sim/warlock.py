"""Warlock fight for Sunken City (map 2.5.2c triggers, 2026-12-23 rework; docs/warlock.md).

Unit O00A: strength 12 + 1.2, agility 9 + 0.9, intellect 29 + 2.9 per level; Attribute Bonus A0F6 rank 1 adds + 4 STR and
+ 4 INT (green). White hit 17 + 1d1 = 18 plus 0.75 x INT (DCS), attack type Magic, ranged 700, cooldown 1.85. Primary INT.
Ability rank 1. Spec level on A0LF: 1 Demonology, 2 Destruction, 3 Affliction.

Damage kinds: attacks (Chaos Bolt is a code attack of the Chaos type) have no damage type, crit and take the item
penetration; Haunt, Agony, Immolate, Incinerate, Siphon Life, Rain of Fire and Malefic Hood are Magical Type spells;
Backdraft is an untyped spell of the attacker; Havoc and the cleave of Demon Rage are ENHANCED (armour only, once more).
Chances are expected values: a proc deals its probability; Haunt, Agony and Drain Soul are distributions of expiry times;
imps enter once per second with their expected mass; Revel in Pain is a probability per demon.
"""

from __future__ import annotations

import re

from sunken_sim.attack_procs import from_stats as attack_procs
from sunken_sim.expiry_buff import _Buff
from sunken_sim.ledger import Ledger, attach
from sunken_sim.pressure import max_hp
from sunken_sim.shadow import (
    CHAOS_UNARMORED,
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

WHITE_STR = int(12 + (LEVEL - 1) * 1.2)  # O00A ustr/ustp
WHITE_AGI = int(9 + (LEVEL - 1) * 0.9)  # uagi/uagp
WHITE_INT = int(29 + (LEVEL - 1) * 2.9)  # uint/uinp
BASE_STR = WHITE_STR + 4  # A0F6 L1 Istr
BASE_AGI = WHITE_AGI
BASE_INT = WHITE_INT + 4  # A0F6 L1 Iint
WHITE_BASE = 18.0  # O00A ua1b 17 + 1d1
SWING = 1.85  # O00A ua1c
BASE_MANA = 175.0
BASE_HP = 230.0

SPECS = ("demonology", "destruction", "affliction")
HERO_CLASS = "Warlock"
RANK = 1
TARGET_LEVEL = LEVEL  # GetUnitLevel(target) for Drain Soul: assumed equal to the hero's level

TALENT_WRATHGUARD = "I0M2"
TALENT_DRAIN_SOUL = "I0LY"
TALENT_CHAOTIC_ENERGIES = "I0M4"
TALENT_INCINERATE = "I043"
TALENT_SOUL_LEECH = "I0PJ"
TALENT_MALEFIC_GRASP = "I0LX"
TALENT_HAVOC = "I0M3"
TALENT_DEMONIC_FURY = "I0M1"
TALENT_CONSUMPTION = "I0LZ"
TALENT_ACCELERATION = "I0PK"
TALENT_IMPLOSION = "I040"
TALENT_RAIN_OF_FIRE = "I0TQ"
TALENT_GRIMOIRE = "I0M0"
TALENT_CREMATION = "I0PM"
TALENT_DEMON_RAGE = "I0PL"
TALENT_WITHERED_SOUL = "I0TR"
TALENT_DEMONIC_EMPOWERMENT = "I0PI"
TALENT_ALL_MASTERY = "I0TP"
TALENT_NEXT_PAGE = "I0MD"
TALENT_PREV_PAGE = "I0MC"

TALENTS = {
    TALENT_WRATHGUARD: "Wrathguard",
    TALENT_DRAIN_SOUL: "Drain Soul",
    TALENT_CHAOTIC_ENERGIES: "Chaotic Energies",
    TALENT_INCINERATE: "Incinerate",
    TALENT_SOUL_LEECH: "Soul Leech",
    TALENT_MALEFIC_GRASP: "Malefic Grasp",
    TALENT_HAVOC: "Havoc",
    TALENT_DEMONIC_FURY: "Demonic Fury",
    TALENT_CONSUMPTION: "Consumption",
    TALENT_ACCELERATION: "Acceleration",
    TALENT_IMPLOSION: "Implosion",
    TALENT_RAIN_OF_FIRE: "Rain of Fire",
    TALENT_GRIMOIRE: "Grimoire of Service",
    TALENT_CREMATION: "Cremation",
    TALENT_DEMON_RAGE: "Demon Rage",
    TALENT_WITHERED_SOUL: "Withered Soul",
    TALENT_DEMONIC_EMPOWERMENT: "Demonic Empowerment",
    TALENT_ALL_MASTERY: "Mastery of All",
}

# Pages are UI only.
IGNORED_TALENTS = frozenset({TALENT_NEXT_PAGE, TALENT_PREV_PAGE})

HAUNT_DUR = 10.0  # A046 B00V, armour - 2
AGONY_DUR = 12.0  # A0MZ B08R
IMMOLATE_DUR = 8.0  # A0LH B08N
WRATH_DUR = 10.0  # A0E2 B033, A0KZ B03U
CB_DUR = 4.0  # A0QZ B08Z
DRAIN_SOUL_DUR = 6.0  # A0R1 B01L
SIPHON_CHANNEL = 6.0  # A0EG
FELGUARD_LIFE, FELGUARD_SWING = 12.0, 1.5
IMP_LIFE, IMP_SWING = 10.0, 1.35
FIREBOLT_PERIOD = 2.0  # A0R4

ITEM_GULDAN = "I0TS"  # Life Tap: - 8% of the full cooldown on all other abilities
ITEM_SARGERAS = "I0TT"  # Backdraft x 1.25
ITEM_ASHEN_MANTLE = "I0TU"  # demons get Firebolt
ITEM_SINISTER_GAZE = "I0TV"  # Haunt - 1.5 s
ITEM_SKULL = "I0TW"  # Felguard duration x 1.2, Imp + 1.2 s
ITEM_MALEFIC_HOOD = "I0TX"  # 33% x Luck on Haunt / Agony / Immolate applications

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
        if first and bonus.get("primary") and not item.intel and not item.all_stats:
            intel += bonus["primary"]
        elif not first:
            intel += bonus.get("primary", 0)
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
        intel += 4 + 2 * LEVEL  # Acquire_Glyph: the primary attribute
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


def _cooldown(base: float, stats: dict, flat: float) -> float:
    return max(0.5, (base * stats["cd_temp"] - stats["flat_cdr"] - flat) / (1.0 + stats["haste"]))


# damage kinds
_ATTACK = 0  # IsDamageAttack: the auto attack, Chaos Bolt
_MAGIC = 2  # Magical Type spell
_PLAIN = 3  # untyped spell: Backdraft, the Fire Orb splash
_ENH = 4  # DAMAGE_TYPE_ENHANCED: armour only (Havoc, the Sulfuras echo)

NAMES = ("Summon Felguard", "Demonwrath", "Haunt", "Chaos Bolt", "Siphon Life", "Life Tap")
B_FELGUARD, B_WRATH, B_HAUNT, B_CB, B_SIPHON, B_TAP = range(6)
BASE_CD = (12.0, 6.0, 7.0, 12.0, 3.0, 4.0)
COST = (40.0, 40.0, 35.0, 40.0, 20.0, 0.0)
TAP_VALUE = 25.0 + 25.0 * LEVEL
IMP, FELGUARD = 0, 1

# (Haunt spread over the pack, Life Tap 0 never / 1 when the mana fits / 2 on cooldown, Siphon Life). Measured with the exact
# kernel on 4000 random builds per spec against all combinations: mean loss below 0.03%
POLICIES = {
    "demonology": ((False, 2, False), (True, 2, False), (False, 0, False), (True, 0, False)),
    "destruction": ((False, 2, False), (True, 2, False), (False, 0, False)),
    "affliction": ((False, 2, True), (True, 2, True), (True, 2, False), (False, 2, False)),
}

def simulate(build: Build, targets: int = 5, spec: str = "demonology") -> Report:
    """Best of the spec's policies."""
    best = None
    for policy in POLICIES[spec]:
        report = _simulate(build, targets, spec, policy)
        if best is None or report.dps > best.dps + 1e-9:
            best = report
    return best


def _simulate(build: Build, targets: int, spec: str, policy: tuple) -> Report:
    spread, tap_mode, use_siphon = policy
    if spec not in SPECS:
        raise ValueError(spec)
    if targets < 1:
        raise ValueError(targets)
    stats = stats_of(build)
    has = lambda code: _has(build, code)  # noqa: E731
    wears = lambda code: _wears(build, code)  # noqa: E731
    demo, destro, affli = spec == "demonology", spec == "destruction", spec == "affliction"
    all_mastery = has(TALENT_ALL_MASTERY)
    intel = float(int(stats["int"]))  # GetHeroStatBJ is an integer
    mastery = stats["mastery"]
    luck = 1.0 + stats["luck"]
    mana_max = stats["mana_max"]
    hp_max = stats["hp"]
    potency = stats["potency"]
    pen = stats["armor_pen"]
    white = WHITE_BASE + 0.75 * intel
    dcs_base = white + stats["damage"]
    affli_flat = 5.0 + 0.07 * intel if affli else 0.0  # PreDamage_Increase: A0LF level 3 only
    mastery_rate = 0.05 + 0.005 * mastery if affli or all_mastery else 0.0
    wrath_as = 0.15 + (0.20 if has(TALENT_DEMONIC_FURY) else 0.0)
    demon_as = 0.08 + 0.006 * mastery if demo or all_mastery else 0.0
    demon_crit = stats["summon_crit"] + (7.0 if stats["motw"] else 0.0)
    if has(TALENT_DEMONIC_EMPOWERMENT):
        demon_crit += 10.0 + 0.25 * stats["crit"]
    demon_share = max(0.0, min(100.0, demon_crit)) / 100.0
    crit_stat = stats["crit"] + (5.0 + 0.5 * mastery if destro or all_mastery else 0.0)
    hood = wears(ITEM_MALEFIC_HOOD)
    ashen = wears(ITEM_ASHEN_MANTLE)

    sources = Ledger({
        "Автоатака": 0.0,
        "Haunt": 0.0,
        "Haunt (повтор)": 0.0,
        "Agony": 0.0,
        "Immolate": 0.0,
        "Incinerate": 0.0,
        "Felguard": 0.0,
        "Imp": 0.0,
        "Backdraft": 0.0,
        "Backdraft (демоны)": 0.0,
        "Chaos Bolt": 0.0,
        "Siphon Life": 0.0,
        "Rain of Fire": 0.0,
        "Havoc": 0.0,
        "Demon Rage": 0.0,
        "Malefic Hood": 0.0,
        "Firebolt": 0.0,
    })
    procs = attack_procs(build, stats, stats["luck"])
    actions: list[tuple[float, str]] = []
    mana = mana_max
    mana_time = 0.0
    hp = hp_max
    sulfuras = Sulfuras() if _wears(build, "I0BR") else None
    cast_time = CAST_POINT + CAST_BACKSWING

    haunt = [_Buff() for _ in range(targets)]
    agony = [_Buff() for _ in range(targets)]
    drain = _Buff()
    haunt_end = [-1.0] * targets  # of the last Haunt cast on the target: the spread policy reads it
    wither = [0.0] * targets
    immolate_until = -1.0
    wrath_until = -1.0
    cb_until = -1.0
    siphon_until = -1.0
    siphon_at, siphon_period = 0.0, 0.0
    waves, wave_at, wave_gap = 0, 0.0, 0.0
    casts = 0
    imp_mass = 0.0
    demons: list[dict] = []
    nxt = [0.0] * 6
    full_cd = [0.0] * 6

    def share(chance: float) -> float:
        return max(0.0, min(1.0, chance))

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

    def heal(amount: float) -> None:
        nonlocal hp
        hp = min(hp_max, hp + amount)

    def dcs(now: float) -> float:
        return dcs_base * 1.35 if now < wrath_until else dcs_base  # DCS_Other_Damage_Sources: B033

    def taken(t: int, now: float, p: float) -> float:
        armor = DUMMY_ARMOR - wither[t] - p
        m = min(1.0, haunt[t].mass(now))
        if m <= 0.0:
            return armor_taken(armor)
        return (1.0 - m) * armor_taken(armor) + m * armor_taken(armor - 2.0)

    def hero_crit(now: float) -> float:
        chance = crit_stat
        if has(TALENT_DEMONIC_EMPOWERMENT):
            alive = 0.0
            for d in demons:
                if d["die"] > now:
                    alive += d["w"]
            chance += 3.0 * alive
        return chance

    def rating(now: float) -> float:
        bonus = stats["rating"]
        if has(TALENT_CREMATION):
            bonus += 0.15
        if has(TALENT_INCINERATE) and now < immolate_until:
            bonus += 0.30
        return bonus

    def hit(name: str, kind: int, raw: float, pot_scale: float, now: float, t: int, count: float,
            chaos: bool = False) -> float:
        """Expected damage of one instance of the Warlock on target t, added count times."""
        if now >= FIGHT or count <= 0.0:
            return 0.0
        if kind == _ENH:
            dealt = raw * taken(t, now, 0.0)
            sources.add_exec(name, dealt * count, now, 1.0)
            return dealt
        amount = raw + potency * pot_scale
        if affli:
            amount += affli_flat * min(1.0, agony[t].mass(now))
        if kind == _MAGIC:
            bonus = 1.0 + stats["magic_add"]
            if stats["sulfuron"]:
                bonus += 0.13 + 0.25 * target_hp(now)
            if stats["spellbinder"]:
                bonus += 0.05 + 0.005 * mastery
            amount *= bonus
        elif kind == _ATTACK:
            amount *= 1.0 + (0.18 if stats["aruzal"] and target_hp(now) <= 0.25 else 0.0)
        if stats["glass"]:
            amount *= 1.15
        if chaos:
            amount *= CHAOS_UNARMORED
        if kind == _ATTACK or (kind == _MAGIC and stats["spell_crit"]):
            mult = (2.0 if kind == _ATTACK else stats["spell_mult"]) + rating(now)
            c = max(0.0, min(100.0, hero_crit(now))) / 100.0
            amount *= 1.0 + c * (mult - 1.0)
        dealt = amount * taken(t, now, pen if kind == _ATTACK else 0.0)
        sources.add_exec(name, dealt * count, now, 1.0)
        note_damage_mana(count)
        return dealt

    def summon_hit(name: str, raw: float, now: float, t: int, count: float, *, attack: bool, inc: float = 0.0,
                   chaos: bool = False) -> float:
        """A demon's damage: Potency (Predaplant Thorn x 2 on attacks), Pet Damage, the owner's DamageIncrease entries."""
        if now >= FIGHT or count <= 0.0:
            return 0.0
        amount = raw + potency * (stats["attack_potency"] if attack else 1.0)
        if affli:
            amount += affli_flat * min(1.0, agony[t].mass(now))
        amount *= 1.0 + stats["pet_damage"]
        pool = 1.0 + inc
        if stats["motw"]:
            pool += 0.18
        if attack:
            pool += stats["summon_fury"]
        amount *= pool
        if stats["glass"]:
            amount *= 1.15
        if chaos:
            amount *= CHAOS_UNARMORED
        if attack:
            amount *= 1.0 + demon_share * (1.0 + stats["summon_rating"])
        dealt = amount * taken(t, now, 0.0)
        sources.add_exec(name, dealt * count, now, 1.0)
        if stats["skyfeather"]:
            recover(now)
            gain_mana(0.01 * dealt * (1.0 + 0.01 * (mana_max / 25.0)) * count)
        return dealt

    def malefic(t: int, now: float, p: float) -> None:
        if hood:
            hit("Malefic Hood", _MAGIC, 30.0 + 0.30 * intel, 1.0, now, t, p * share(0.33 * luck))

    def agony_apply(t: int, now: float, p: float) -> None:
        if destro or p <= 0.0 or now >= FIGHT:  # Destruction has no A0LI
            return
        agony[t].maybe(now, AGONY_DUR, p, p)
        malefic(t, now, p)

    def haunt_raw(now: float) -> float:
        return (10.0 * RANK + 0.15 * intel) + (0.10 * dcs(now) if has(TALENT_DRAIN_SOUL) else 0.0)

    def creeping(now: float) -> float:
        return 0.12 + 0.12 * dcs(now) / 100.0 if has(TALENT_ACCELERATION) else 0.0

    def haunt_apply(t: int, now: float, p: float) -> None:
        """Haunt_Apply with probability p."""
        if p <= 0.0 or now >= FIGHT:
            return
        if has(TALENT_WITHERED_SOUL):
            wither[t] = min(8.0, wither[t] + p)
        again = p * min(1.0, haunt[t].mass(now))
        if again > 0.0:
            raw = haunt_raw(now) * 10.0 * (1.0 + mastery_rate + creeping(now))
            hit("Haunt (повтор)", _MAGIC, raw, 1.0, now, t, again)
            agony_apply(t, now, again)
        haunt[t].maybe(now, HAUNT_DUR, p, p)
        malefic(t, now, p)

    def spawn(kind: int, now: float, w: float) -> None:
        if kind == IMP:
            life = IMP_LIFE + (1.2 if wears(ITEM_SKULL) else 0.0)
            raw = 6.0 * RANK + int(0.10 * dcs(now)) + 1.0
        else:
            life = FELGUARD_LIFE * (1.2 if wears(ITEM_SKULL) else 1.0)
            raw = 7.0 + int(8.0 * RANK + 0.20 * dcs(now) + 0.02 * hp_max) + 1.0
        demons.append({"kind": kind, "next": now, "die": now + life, "w": w, "raw": raw, "wrath": -1.0, "revel": 0.0,
                       "bolt": now})

    def imp_roll(now: float, chance: float, count: float) -> None:
        """Implosion: the chance x 0.75 per live imp (linear between whole imps), gathered for the next second."""
        nonlocal imp_mass
        if not has(TALENT_IMPLOSION) or count <= 0.0 or now >= FIGHT:
            return
        n = imp_mass
        for d in demons:
            if d["kind"] == IMP and d["die"] > now:
                n += d["w"]
        factor = 1.0
        while n >= 1.0:
            factor *= 0.75
            n -= 1.0
        factor *= 1.0 - 0.25 * n
        imp_mass += count * share(chance * factor * luck)

    def backdraft(now: float, t: int, p: float, hero: bool) -> None:
        """Backdraft_Damage around target t: full on it, half on the others within 200."""
        if p <= 0.0 or now >= FIGHT:
            return
        raw = 20.0 + 0.40 * dcs(now)
        if wears(ITEM_SARGERAS):
            raw *= 1.25
        for u in range(targets):
            part = raw if u == t else raw / 2.0
            if hero:
                hit("Backdraft", _PLAIN, part, 1.0, now, u, p)
            else:
                summon_hit("Backdraft (демоны)", part, now, u, p, attack=False)
        if destro and hero and nxt[B_CB] > now:
            nxt[B_CB] = max(now, nxt[B_CB] - 0.75 * p)
        imp_roll(now, 0.50, p)

    def backdraft_on_attack(now: float, crit_share: float, hero: bool, weight: float) -> None:
        if affli:  # Siphon Life in place of A0QX
            return
        chance = ((crit_share * 30.0 + (1.0 - crit_share) * 12.0) + 0.08 * dcs(now)) / 100.0
        if not hero:
            chance *= 0.5
        if has(TALENT_CREMATION):
            chance *= 1.2
        backdraft(now, 0, share(chance * luck) * weight, hero)

    def havoc(now: float, dealt: float, count: float) -> None:
        if has(TALENT_HAVOC):
            for u in range(targets):
                hit("Havoc", _ENH, 0.12 * dealt, 0.0, now, u, min(1.0, haunt[u].mass(now)) * count)

    def demon_attack(d: dict, now: float) -> None:
        w = d["w"]
        inc = 0.50 * d["revel"]  # Revel in Pain B08Y: the next damage of the demon
        d["revel"] = 0.0
        agony_apply(0, now, share(0.05 * luck) * w)
        if d["kind"] == IMP:
            dealt = summon_hit("Imp", d["raw"], now, 0, w, attack=True, inc=inc)
            havoc(now, dealt, w)
            swing = IMP_SWING
        else:
            wrathguard = has(TALENT_WRATHGUARD)
            dealt = summon_hit("Felguard", d["raw"], now, 0, w, attack=True, inc=inc, chaos=wrathguard)
            if wrathguard:
                havoc(now, dealt, w)
            if has(TALENT_DEMON_RAGE):  # alone, the target takes the cleave itself
                for u in range(1 if targets > 1 else 0, targets):
                    hit("Demon Rage", _ENH, 0.15 * dealt, 0.0, now, u, w)
            swing = FELGUARD_SWING * (1.20 if has(TALENT_CONSUMPTION) else 1.0)
        backdraft_on_attack(now, demon_share, False, w)
        speed = stats["summon_speed"] + demon_as + (wrath_as if now < d["wrath"] else 0.0)
        d["next"] = now + swing / (1.0 + speed)

    def haunt_tick(now: float) -> None:
        raw = haunt_raw(now)
        for t in range(targets):
            m = min(1.0, haunt[t].mass(now))
            if m <= 0.0:
                continue
            twice = has(TALENT_MALEFIC_GRASP) and t == 0 and now < siphon_until
            for _i in range(2 if twice else 1):
                hit("Haunt", _MAGIC, raw, 1.0, now, t, m)
                agony_apply(t, now, m * share(0.20 * luck))
                if has(TALENT_DRAIN_SOUL):
                    drain.maybe(now, DRAIN_SOUL_DUR, 0.0, m * share(0.12 * luck))

    def agony_tick(now: float) -> None:
        revels = 0.0
        for t in range(targets):
            m = min(1.0, agony[t].mass(now))
            if m <= 0.0:
                continue
            hit("Agony", _MAGIC, 5.0 + 0.10 * intel, 1.0, now, t, m)
            revels += m * share(0.20 * luck)
        if demo and revels > 0.0:  # a random demon without the buff
            free = 0.0
            for d in demons:
                free += d["w"] * (1.0 - d["revel"])
            if free > 0.0:
                for d in demons:
                    d["revel"] = min(1.0, d["revel"] + revels * (1.0 - d["revel"]) / free)

    def immolate_tick(now: float) -> None:
        if now >= immolate_until:
            return
        raw = 5.0 * RANK + 0.10 * dcs(now)
        for t in range(targets):
            count = 1.0 + share(stats["crit"] / 100.0 * luck)
            if has(TALENT_MALEFIC_GRASP):
                count += share(0.20 * luck) * min(1.0, agony[t].mass(now))
            hit("Immolate", _MAGIC, raw, 1.0, now, t, count)

    def siphon_tick(now: float) -> None:
        hit("Siphon Life", _MAGIC, (10.0 + 5.0 * LEVEL + 0.65 * intel) / 4.0, 1.0, now, 0, 1.0)
        heal((18.0 + 0.08 * hp_max) / 4.0)
        agony_apply(0, now, share(0.05 * luck))
        if has(TALENT_SOUL_LEECH):
            haunt_apply(0, now, share(0.04 * luck))
        imp_roll(now, 0.20, 1.0)

    def fire_wave(now: float) -> None:
        nonlocal immolate_until
        raw = 5.0 + 0.20 * dcs(now)
        for t in range(targets):
            hit("Rain of Fire", _MAGIC, raw, 1.0, now, t, 1.0)
        immolate_until = max(immolate_until, now + IMMOLATE_DUR)
        if not affli:
            p = share((5.0 + 0.20 * stats["crit"]) / 100.0 * luck)
            for t in range(targets):
                backdraft(now, t, p, True)

    def attack_heal(now: float) -> None:
        """Backdraft level 1: every attack heals the Warlock."""
        if not affli:
            heal(12.0 + (0.25 * dcs(now) + 0.015 * hp_max))

    def item_effects(now: float) -> None:
        """Item effects of an attack (IsDamageAttack)."""
        recover(now)
        gain_mana(attack_mana_gain(stats))
        if stats["fire_orb"]:
            for t in range(targets):
                hit("Всплеск огня", _PLAIN, 20.0 + 0.35 * stats["int"], 1.0, now, t, 1.0)
        if sulfuras is not None:
            if sulfuras.attack():
                for t in range(targets):
                    hit("Sulfuras", _MAGIC, stats["int"], 1.0, now, t, 1.0)
            hit("Sulfuras (удар)", _ENH, dcs(now), 0.0, now, 0, sulfuras_echo_chance(stats["luck"]))

    def attack(now: float) -> None:
        nonlocal cb_until
        crit_share = max(0.0, min(100.0, hero_crit(now))) / 100.0
        agony_apply(0, now, share(0.05 * luck))
        attack_heal(now)
        # Roar on the base damage only; Drain Soul A0R1 (5 + 5 x target level) is not in DCS
        power = (white * 1.35 if now < wrath_until else white) + stats["damage"]
        if has(TALENT_DRAIN_SOUL):
            power += (5.0 + 5.0 * TARGET_LEVEL) * drain.mass(now)
        dealt = hit("Автоатака", _ATTACK, power, stats["attack_potency"], now, 0, stats["auto_pct"])
        havoc(now, dealt, stats["auto_pct"])
        backdraft_on_attack(now, crit_share, True, 1.0)
        if now < cb_until:  # the bolt: a code attack
            cb_until = -1.0
            attack_heal(now)
            raw = (75.0 + 1.5 * dcs(now)) * (1.0 + 0.01 * stats["crit"])
            if has(TALENT_CHAOTIC_ENERGIES):
                raw *= 1.255  # 1 + 0.01 .. 0.50
            dealt = hit("Chaos Bolt", _ATTACK, raw, stats["attack_potency"], now, 0, 1.0, True)
            havoc(now, dealt, 1.0)
            backdraft_on_attack(now, crit_share, True, 1.0)
        item_effects(now)
        procs.on_attack(now, 100.0 * crit_share)

    def attack_interval(now: float) -> float:
        speed = stats["attack_speed"] + procs.bonus(now)
        if now < wrath_until:
            speed += wrath_as
        speed = min(4.0, max(-0.8, speed))
        return SWING * (1.20 if stats["galactic"] else 1.0) / (1.0 + speed)

    haunt_at = 1.0
    agony_at = 1.0
    immolate_at = 1.0
    flush_at = 1.0
    next_attack = 0.0
    busy = 0.0
    clock = 0.0
    far = FIGHT * 10.0
    guard = 0
    while True:
        guard += 1
        if guard > 400000:
            break
        free_at = max(busy, clock, siphon_until)
        attack_at = max(next_attack, free_at)
        cast_at = far
        choice = -1
        for b in range(6):
            if (b == B_CB and not destro) or (b == B_SIPHON and not use_siphon) or (b == B_TAP and not tap_mode):
                continue
            ready = max(nxt[b], free_at)
            if b == B_TAP:
                if hp - TAP_VALUE < 0.30 * hp_max:
                    continue
                guess = min(mana_max, mana + stats["mana_regen"] * max(0.0, ready - mana_time))
                if tap_mode == 1 and guess > mana_max - 0.40 * TAP_VALUE:
                    continue
            if b == B_WRATH:  # again when it runs out or a Felguard lacks it
                due = wrath_until - 1.0
                for d in demons:
                    if d["kind"] == FELGUARD and d["die"] > ready and d["wrath"] < d["die"]:
                        due = min(due, max(d["next"] - 0.5, d["wrath"] - 1.0))
                ready = max(ready, due)
            if b == B_SIPHON and ready >= FIGHT - 0.5:
                continue
            if ready < cast_at - 1e-9:
                cast_at, choice = ready, b
        unit_at, bolt_at = far, far
        unit = bolt = None
        for d in demons:
            at = min(d["next"], d["die"])
            if at < unit_at:
                unit_at, unit = at, d
            if ashen and d["bolt"] < d["die"] and d["bolt"] < bolt_at:
                bolt_at, bolt = d["bolt"], d
        wave = wave_at if waves else far
        siphon = siphon_at if siphon_at <= siphon_until + 1e-9 else far
        moment = min(attack_at, cast_at, unit_at, bolt_at, wave, siphon, haunt_at, agony_at, immolate_at, flush_at)
        if moment >= FIGHT:
            break
        clock = moment
        if moment == siphon:
            siphon_at = moment + siphon_period
            siphon_tick(moment)
            continue
        if moment == wave:
            waves -= 1
            wave_at = moment + wave_gap
            fire_wave(moment)
            continue
        if moment == haunt_at:
            haunt_tick(moment)
            haunt_at = moment + 1.0 / (1.0 + mastery_rate + creeping(moment))
            continue
        if moment == agony_at:
            agony_tick(moment)
            agony_at = moment + 1.0 / (1.0 + creeping(moment))
            continue
        if moment == immolate_at:
            immolate_tick(moment)
            immolate_at = moment + 1.5 / (1.0 + mastery_rate)
            continue
        if moment == flush_at:
            weight = imp_mass
            imp_mass = 0.0
            if weight > 1e-12:
                spawn(IMP, moment, weight)
            flush_at = moment + 1.0
            continue
        if bolt is not None and moment == bolt_at:
            bolt["bolt"] = moment + FIREBOLT_PERIOD
            for t in range(targets):  # Phoenix Fire: a random enemy
                summon_hit("Firebolt", 10.0 + 0.10 * intel, moment, t, bolt["w"] / targets, attack=False)
            continue
        if unit is not None and moment == unit_at:
            if unit["die"] <= unit["next"]:
                demons.remove(unit)
            else:
                demon_attack(unit, moment)
            continue
        if choice >= 0 and cast_at <= attack_at:
            if not pay(COST[choice], moment):
                nxt[choice] = moment + 0.25
                continue
            actions.append((moment, NAMES[choice]))
            instant = choice in (B_CB, B_TAP)  # Absk, AOwk
            hit_at = moment if instant else moment + CAST_POINT
            busy = (moment if instant else moment + cast_time) + stats["cast_stun_lock"]
            if sulfuras is not None:
                sulfuras.cast()
            full_cd[choice] = _cooldown(BASE_CD[choice], stats, 1.5 if choice == B_HAUNT and wears(ITEM_SINISTER_GAZE) else 0.0)
            nxt[choice] = moment + full_cd[choice]
            if choice == B_FELGUARD:
                immolate_until = hit_at + IMMOLATE_DUR
                for t in range(targets):
                    if has(TALENT_INCINERATE):
                        raw = (5.0 * RANK + 0.10 * dcs(hit_at)) * 8.0 * (1.0 + mastery_rate)
                        hit("Incinerate", _MAGIC, raw, 1.0, hit_at, t, 1.0)
                    malefic(t, hit_at, 1.0)
                if has(TALENT_RAIN_OF_FIRE):
                    speed = 0.5 * (stats["attack_speed"] + (wrath_as if hit_at < wrath_until else 0.0))
                    waves = int(5.0 * (1.0 + speed) + 0.5)
                    wave_gap = 1.0 / (1.0 + speed)
                    wave_at = hit_at + wave_gap
                for _i in range(2 if demo else 1):
                    spawn(FELGUARD, hit_at, 1.0)
            elif choice == B_WRATH:
                heal(0.60 * (200.0 * RANK + 1.00 * intel))
                # Get_Felguard_AD_Scaling / Get_Imp_AD_Scaling run before the new B033 lands
                felguard = 7.0 + int(8.0 * RANK + 0.20 * dcs(hit_at) + 0.02 * hp_max) + 1.0
                imp = 6.0 * RANK + int(0.10 * dcs(hit_at)) + 1.0
                for d in demons:
                    d["wrath"] = hit_at + WRATH_DUR
                    d["raw"] = imp if d["kind"] == IMP else felguard
                wrath_until = hit_at + WRATH_DUR
            elif choice == B_HAUNT:
                target = 0
                if spread:
                    for t in range(targets):
                        if haunt_end[t] <= hit_at:
                            target = t
                            break
                        if haunt_end[t] < haunt_end[target]:
                            target = t
                haunt_end[target] = hit_at + HAUNT_DUR
                haunt_apply(target, hit_at, 1.0)
            elif choice == B_CB:
                cb_until = moment + CB_DUR
            elif choice == B_TAP:
                hp -= TAP_VALUE
                gain_mana(0.40 * TAP_VALUE)
                if wears(ITEM_GULDAN):
                    for other in range(B_TAP):
                        if nxt[other] > moment:
                            nxt[other] = max(moment, nxt[other] - 0.08 * full_cd[other])
            else:
                # channelled until it is full or another ability is ready
                siphon_period = 0.25 / (1.0 + mastery_rate)
                stop = hit_at + SIPHON_CHANNEL
                for other in (B_FELGUARD, B_WRATH, B_HAUNT):
                    when = nxt[other]
                    if other == B_WRATH:
                        when = max(when, wrath_until - 1.0)
                    if when > hit_at:
                        stop = min(stop, when)
                siphon_until = max(hit_at + siphon_period, stop)
                siphon_at = hit_at + siphon_period
            casts += 1
            if has(TALENT_GRIMOIRE) and casts % 8 == 0:
                spawn(FELGUARD, hit_at, 1.0)
            next_attack = max(next_attack, busy)
            continue
        attack(moment)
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
