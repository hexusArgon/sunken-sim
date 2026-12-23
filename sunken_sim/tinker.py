"""Tinker fight for Sunken City (map 2.5.2c triggers, 2026-12-23 rework; docs/tinker.md).

Unit N03Y (base Ntin: attack cooldown 2.00, STR + 2.4, AGI + 1.0 per level): strength 24 + 2.4, agility 10 + 1.0,
intellect 16 + 1.6; Attribute Bonus A0F6 rank 1 adds + 4 STR and + 4 INT (green). White hit 12 + 1d1 = 13 plus 0.75 x STR
(DCS), siege, ranged 600; Exosuit N04I (Nanotech): melee 80. Primary STR. Ability rank 1. Spec level on A0NB:
1 Engineering, 2 Demolitions, 3 Nanotech.

Damage kinds: attacks have no damage type, crit and take the item penetration; Homing Missiles, the Suicide Goblin's
explosion and Napalm are Physical Type, Ion Grenade, Lightning Rod, Electric Discharge and the missiles in Exosuit
Magical Type spells of the hero; goblins, sentries, Zap and the sentries' missiles in Engineering are untyped summon
damage. Chances are expected values: a proc deals its probability, Napalm and Overclocked are distributions of expiry
times, Master Engineer's goblins enter once per second with their expected mass.
"""

from __future__ import annotations

import re

from sunken_sim.attack_procs import frenzy_chance, from_stats as attack_procs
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

WHITE_STR = int(24 + (LEVEL - 1) * 2.4)  # N03Y ustr, Ntin per level
WHITE_AGI = int(10 + (LEVEL - 1) * 1.0)  # uagi, Ntin per level
WHITE_INT = int(16 + (LEVEL - 1) * 1.6)  # uint / uinp
BASE_STR = WHITE_STR + 4  # A0F6 L1 Istr
BASE_AGI = WHITE_AGI
BASE_INT = WHITE_INT + 4  # A0F6 L1 Iint
WHITE_BASE = 13.0  # DCS BaseDamage 12 + 1
SWING = 2.00  # Ntin
BASE_MANA = 120.0
BASE_HP = 300.0

SPECS = ("engineering", "demolitions", "nanotech")
HERO_CLASS = "Tinker"
RANK = 1

TALENT_BATTERY = "I0N3"
TALENT_ROCKET_BOOTS = "I0I6"
TALENT_ROCKETPACK = "I0N7"
TALENT_ROD = "I0Q5"
TALENT_LOCKING = "I0N8"
TALENT_PRODUCTION = "I0N9"
TALENT_NANO_DECON = "I0N6"
TALENT_REPEATER = "I0N2"
TALENT_REPAIR = "I0N4"
TALENT_NEXT_PAGE = "I0MD"
TALENT_OILED = "I0Q3"
TALENT_CORE = "I0Q2"
TALENT_CLUSTER = "I0EF"
TALENT_SHIELDTRONIC = "I0N5"
TALENT_TURRET = "I0Q4"
TALENT_GAMBLER = "I0S0"
TALENT_WRIST = "I0S1"
TALENT_DISCHARGE = "I0Q1"
TALENT_OVERCLOCK = "I0S2"
TALENT_PREV_PAGE = "I0MC"

TALENTS = {
    TALENT_BATTERY: "Battery Pack",
    TALENT_ROCKET_BOOTS: "Rocket Boots",
    TALENT_ROCKETPACK: "Rocketpack",
    TALENT_ROD: "Lightning Rod",
    TALENT_LOCKING: "Target Locking",
    TALENT_PRODUCTION: "Advanced Production",
    TALENT_NANO_DECON: "Nano Deconstruction",
    TALENT_REPEATER: "Repeater Cannon",
    TALENT_REPAIR: "Field Repair",
    TALENT_OILED: "Oiled Munition",
    TALENT_CORE: "Unstable Core",
    TALENT_CLUSTER: "Cluster Rockets",
    TALENT_SHIELDTRONIC: "Shieldtronic Gear",
    TALENT_TURRET: "Pocket Turret",
    TALENT_GAMBLER: "Master Gambler",
    TALENT_WRIST: "Wrist Launcher",
    TALENT_DISCHARGE: "Electric Discharge",
    TALENT_OVERCLOCK: "Overclocking",
}

# Nano Deconstruction: a heal on lethal damage (health never falls below 1). Rocket Boots: Potency only while moving.
IGNORED_TALENTS = frozenset({TALENT_NANO_DECON, TALENT_ROCKET_BOOTS, TALENT_NEXT_PAGE, TALENT_PREV_PAGE})

ITEM_FLAMMABLE = "I0S3"
ITEM_WELDING = "I0S4"
ITEM_BOX = "I0S5"
ITEM_BELT = "I0S6"

FACTORY_EVERY = 0.45  # udg_PocketFactory_Timer: 5 goblins in 2.5 s, 6 in 3.0 s
GOBLIN_LIFE, GOBLIN_SWING, GOBLIN_BASE = 21.0, 1.3, 3.0  # n04K / n040 / n04H: ua1b 2 + 1d1
ENGINEER_LIFE, ENGINEER_CAP = 10.5, 18.0  # 0.50 x Clockwerk_Duration, Clockwerk_Group < 18
SUICIDE_DELAY = 1.0  # ASSUMPTION: spawned 100 from the hero, move speed 295: the first attack lands after 1 s
SENTRY_LIFE, SENTRY_SWING, SENTRY_BASE = 20.0, 1.0, 15.0  # o013 ua1b 14 + 1d1
SENTRY_FLIGHT = 400.0 / 900.0  # A08T amsp 900. ASSUMPTION: the sentry stands 400 from its target
ZAP_MANA, ZAP_CD = 60.0, 5.0  # A0A3
IONIZED = 7.0  # A0QR B070
ION_STUN = 1.5
OVERCLOCK_AS, OVERCLOCK_DUR = 0.50, 4.0  # B00F (Attack_Speed, Summons_AS A0QG), A0B3
NAPALM_SLOTS = 8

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
_ATTACK = 0  # IsDamageAttack: the auto attack
_PHYS = 1  # Physical Type spell
_MAGIC = 2  # Magical Type spell
_PLAIN = 3  # untyped spell: the Fire Orb splash
_ENH = 4  # DAMAGE_TYPE_ENHANCED: armour only (the Sulfuras echo)

NAMES = ("Exosuit", "Pocket Factory", "Minigun Sentry", "Ion Grenade", "Homing Missiles", "Reinforce")
B_EXO, B_FACTORY, B_SENTRY, B_ION, B_HM, B_REINFORCE = range(6)
BASE_CD = (5.0, 21.0, 5.0, 15.0, 4.0, 10.0)
COST = (20.0, 50.0, 15.0, 25.0, 10.0, 25.0)

# Exosuit worn or not (Nanotech only). Always cast, better in every one of 2 700 random builds: Reinforce with goblins or
# nanobots alive; Homing Missiles at the ground (spread over the pack)
POLICIES = {"engineering": (False,), "demolitions": (False,), "nanotech": (True, False)}


class _Napalm:
    """Napalm B069 on one target: (expiry, probability, expected stacks x probability)."""

    __slots__ = ("e", "m", "k")

    def __init__(self) -> None:
        self.e: list[float] = []
        self.m: list[float] = []
        self.k: list[float] = []

    def live(self, now: float) -> tuple[float, float]:
        mass = stacks = 0.0
        for e, m, k in zip(self.e, self.m, self.k):
            if now < e:
                mass += m
                stacks += k
        return mass, stacks

    def apply(self, now: float, duration: float, p: float) -> None:
        """With chance p: burning + 1 stack, else 0 stacks; the duration starts again."""
        if p <= 0.0:
            return
        mass, stacks = self.live(now)
        keep = [i for i, e in enumerate(self.e) if now < e]
        new_e = [self.e[i] for i in keep]
        new_m = [self.m[i] * (1.0 - p) for i in keep]
        new_k = [self.k[i] * (1.0 - p) for i in keep]
        until = now + duration
        if new_e and new_e[-1] == until:
            new_m[-1] = new_m[-1] + p
            new_k[-1] = new_k[-1] + p * (stacks + mass)
        else:
            new_e.append(until)
            new_m.append(p)
            new_k.append(p * (stacks + mass))
        if len(new_e) > NAPALM_SLOTS:  # fold the lightest entry into the next (later) one
            j = 0
            for i in range(1, len(new_e) - 1):
                if new_m[i] < new_m[j]:
                    j = i
            new_m[j + 1] = new_m[j + 1] + new_m[j]
            new_k[j + 1] = new_k[j + 1] + new_k[j]
            del new_e[j], new_m[j], new_k[j]
        self.e, self.m, self.k = new_e, new_m, new_k


def simulate(build: Build, targets: int = 5, spec: str = "engineering") -> Report:
    """Best of the spec's policies."""
    best = None
    for policy in POLICIES[spec]:
        report = _simulate(build, targets, spec, policy)
        if best is None or report.dps > best.dps + 1e-9:
            best = report
    return best


def _simulate(build: Build, targets: int, spec: str, use_exo: bool) -> Report:
    if spec not in SPECS:
        raise ValueError(spec)
    if targets < 1:
        raise ValueError(targets)
    stats = stats_of(build)
    has = lambda code: _has(build, code)  # noqa: E731
    wears = lambda code: _wears(build, code)  # noqa: E731
    eng = spec == "engineering"
    demo = spec == "demolitions"
    nano = spec == "nanotech"
    strength, intel = float(int(stats["str"])), float(int(stats["int"]))  # GetHeroStatBJ is an integer
    mastery = stats["mastery"]
    mana_max = stats["mana_max"]
    potency = stats["potency"]
    pen = stats["armor_pen"]
    power = WHITE_BASE + 0.75 * strength + stats["damage"]  # DCS
    taken0 = armor_taken(DUMMY_ARMOR)
    taken_pen = armor_taken(DUMMY_ARMOR - pen)
    summon_flat = 2.0 + 0.30 * mastery if eng else 0.0  # Engineering: attacks of goblins and sentries
    goblin_raw = GOBLIN_BASE + int(0.18 * power)
    sentry_raw = SENTRY_BASE + int(0.10 * power)
    goblin_cap = 100.0 + (float(int(0.10 * mana_max)) if has(TALENT_BATTERY) else 0.0) + (40.0 if stats["motw"] else 0.0)
    goblin_start = 0.0 if nano else goblin_cap if has(TALENT_BATTERY) or stats["motw"] else 100.0
    sentry_crit = stats["summon_crit"] + (7.0 if stats["motw"] else 0.0) + (15.0 if has(TALENT_LOCKING) else 0.0)
    sentry_inc = 0.10 if has(TALENT_REPEATER) else 0.0  # ASSUMPTION: the dummy is not Heavy / Hero / Divine (else 0.50)
    belt = wears(ITEM_BELT)
    oiled = 1.25 if has(TALENT_OILED) else 1.0
    napalm_dur = 8.0 if has(TALENT_OILED) else 5.0
    missile_raw = 15.0 * RANK + (0.20 * power + 0.15 * strength)
    if demo:
        missile_raw *= 1.10 + 0.01 * mastery
    missile_base = 5.0 + (2.0 if has(TALENT_CLUSTER) else 0.0) + (2.0 if wears(ITEM_BOX) else 0.0)
    missile_cap = 15.0 if wears(ITEM_BOX) else 13.0

    sources = Ledger({
        "Автоатака": 0.0,
        "Гоблины": 0.0,
        "Zap": 0.0,
        "Наноботы": 0.0,
        "Suicide Goblin": 0.0,
        "Suicide Goblin (удар)": 0.0,
        "Minigun Sentry": 0.0,
        "Ракеты турелей": 0.0,
        "Homing Missiles": 0.0,
        "Ion Grenade": 0.0,
        "Napalm": 0.0,
        "Lightning Rod": 0.0,
        "Electric Discharge": 0.0,
    })
    procs = attack_procs(build, stats, stats["luck"])
    frenzy = procs.p > 0.0
    actions: list[tuple[float, str]] = []
    mana = mana_max
    mana_time = 0.0
    sulfuras = Sulfuras() if _wears(build, "I0BR") else None
    cast_time = CAST_POINT + CAST_BACKSWING

    goblins: list[dict] = []
    sentries: list[dict] = []
    volleys: list[tuple[float, float]] = []
    grenades: list[float] = []
    napalm = [_Napalm() for _ in range(targets)]
    overclocked = _Buff()  # B00F on the Tinker
    oc_acc = 0.5  # unbiased dither for the units
    eng_mass = 0.0
    wrist = 0.0
    ion_until = -1.0
    exo = False
    discharged = False
    factory_at, factory_left = 0.0, 0
    nxt = [0.0] * 6

    def luck(now: float) -> float:
        """Luck_Multiplier: Master Gambler + 2% per second of the fight, up to 30%."""
        bonus = stats["luck"]
        if has(TALENT_GAMBLER):
            bonus += 0.01 * min(30.0, 2.0 * float(int(now)))
        return 1.0 + bonus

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

    def engineer(count: float, now: float) -> None:
        """Master Engineer A0C1: every damage instance of the player (not of nanobots, not DISEASE)."""
        nonlocal eng_mass
        if not nano:
            eng_mass += count * share(0.015 * luck(now))

    def hit(name: str, kind: int, raw: float, pot_scale: float, now: float, count: float) -> float:
        """Expected damage of one instance of the Tinker, added count times."""
        if now >= FIGHT or count <= 0.0:
            return 0.0
        engineer(count, now)
        if kind == _ENH:
            dealt = raw * taken0
            sources.add_exec(name, dealt * count, now, 1.0)
            return dealt
        amount = raw + potency * pot_scale
        if kind == _MAGIC or kind == _PHYS:
            bonus = 1.0 + (stats["magic_add"] if kind == _MAGIC else stats["phys_add"])
            if stats["sulfuron"]:
                bonus += 0.13 + 0.25 * target_hp(now)
            if kind == _MAGIC and stats["spellbinder"]:
                bonus += 0.05 + 0.005 * mastery
            amount *= bonus
        elif kind == _ATTACK:
            amount *= 1.0 + (0.18 if stats["aruzal"] and target_hp(now) <= 0.25 else 0.0)
        if stats["glass"]:
            amount *= 1.15
        if kind == _ATTACK or (kind == _MAGIC and stats["spell_crit"]):
            mult = (2.0 if kind == _ATTACK else stats["spell_mult"]) + stats["rating"]
            c = max(0.0, min(100.0, stats["crit"])) / 100.0
            amount *= 1.0 + c * (mult - 1.0)
        dealt = amount * (taken_pen if kind == _ATTACK else taken0)
        sources.add_exec(name, dealt * count, now, 1.0)
        note_damage_mana(count)
        return dealt

    def summon_hit(name: str, raw: float, now: float, count: float, *, attack: bool, chance: float = 0.0,
                   inc: float = 0.0, mult: float = 1.0, unit: dict | None = None, bot: bool = False) -> None:
        """A summon's damage: Potency (Predaplant Thorn x 2 on attacks), Pet Damage, the owner's DamageIncrease entries."""
        if now >= FIGHT or count <= 0.0:
            return
        amount = raw + potency * (stats["attack_potency"] if attack else 1.0)
        pet = 1.0 + stats["pet_damage"]
        if eng:
            recover(now)
            pet += mana / 50.0 / 100.0
        amount *= pet
        pool = 1.0 + inc
        if stats["motw"]:
            pool += 0.18
        if attack:
            pool += stats["summon_fury"]
        if belt and now < ion_until:
            pool += 0.30
        amount *= pool
        if stats["glass"]:
            amount *= 1.15
        amount *= mult
        if attack:
            c = max(0.0, min(100.0, chance)) / 100.0
            amount *= 1.0 + c * (1.0 + stats["summon_rating"])
        dealt = amount * taken0
        sources.add_exec(name, dealt * count, now, 1.0)
        if bot:  # A0BZ: no OnDamage, item or Master Engineer effects
            return
        engineer(count, now)
        if stats["skyfeather"]:
            recover(now)
            gain_mana(0.01 * dealt * (1.0 + 0.01 * (mana_max / 25.0)) * count)
            if unit is not None:
                unit["mana"] = min(goblin_cap, unit["mana"] + 0.0015 * mana_max)

    def burn(t: int, base: float, now: float, weight: float) -> None:
        """Napalm_Apply on target t, weight expected instances."""
        if not demo or now >= FIGHT:
            return
        p = share(base * oiled * luck(now))
        while weight >= 1.0:
            napalm[t].apply(now, napalm_dur, p)
            weight -= 1.0
        if weight > 0.0:
            napalm[t].apply(now, napalm_dur, p * weight)

    def reset_missiles(now: float, count: float) -> None:
        """Rocketpack: each missile hit resets the cooldown with 4% x Luck: the expected remaining cooldown."""
        if not has(TALENT_ROCKETPACK) or now >= FIGHT:
            return
        q = share(0.04 * luck(now))
        while count > 0.0 and nxt[B_HM] > now:
            nxt[B_HM] = now + (nxt[B_HM] - now) * (1.0 - q * min(1.0, count))
            count -= 1.0

    def missile_kind() -> int:
        return _MAGIC if exo else _PHYS

    def unit_overclock(unit: dict, now: float) -> None:
        nonlocal oc_acc
        if not has(TALENT_OVERCLOCK) or unit["oc"] > now:
            return
        oc_acc += share((0.30 if now < ion_until else 0.20) * luck(now))
        if oc_acc >= 1.0 - 1e-9:
            oc_acc -= 1.0
            unit["oc"] = now + OVERCLOCK_DUR

    def goblin_mana(g: dict, now: float) -> None:
        if now > g["mana_time"]:
            g["mana"] = min(goblin_cap, g["mana"] + 1.0 * (now - g["mana_time"]))
        g["mana_time"] = now

    def spawn(now: float, life: float, weight: float) -> None:
        goblins.append({"next": now + (SUICIDE_DELAY if demo else 0.0), "die": now + life, "w": weight,
                        "mana": goblin_start, "mana_time": now, "zap": now, "oc": -1.0})

    def mech_death(weight: float, now: float) -> None:
        """Mechs_Deaths, Field Repair: 2% of max mana (and health)."""
        if has(TALENT_REPAIR):
            recover(now)
            gain_mana(0.02 * mana_max * weight)

    def goblin_attack(g: dict, now: float) -> None:
        w = g["w"]
        if demo:
            # the 1 damage attack of n05R, then its explosion (250: the whole pack) by the hero
            summon_hit("Suicide Goblin (удар)", 1.0, now, w, attack=True, chance=stats["summon_crit"])
            for t in range(targets):
                hit("Suicide Goblin", _PHYS, 20.0 + power, 1.0, now, w)
                burn(t, 0.50, now, w)
            mech_death(w, now)
            return
        goblin_mana(g, now)
        if nano:
            unit_overclock(g, now)
            summon_hit("Наноботы", goblin_raw, now, w, attack=True, chance=stats["summon_crit"], bot=True)
            return
        mult = 0.75 if has(TALENT_SHIELDTRONIC) else 1.0  # n040
        unit_overclock(g, now)
        summon_hit("Гоблины", goblin_raw + summon_flat, now, w, attack=True, chance=stats["summon_crit"], mult=mult, unit=g)
        if g["mana"] >= ZAP_MANA and g["zap"] <= now:
            g["mana"] -= ZAP_MANA
            g["zap"] = now + ZAP_CD
            zap = (10.0 + 0.10 * mana_max) * (1.30 if now < ion_until else 1.0)
            summon_hit("Zap", zap, now, w, attack=False, mult=mult, unit=g)

    def sentry_attack(u: dict, now: float) -> None:
        burn(0, 0.20 if wears(ITEM_FLAMMABLE) else 0.15, now, 1.0)
        unit_overclock(u, now)
        summon_hit("Minigun Sentry", sentry_raw + summon_flat, now, 1.0, attack=True, chance=sentry_crit, inc=sentry_inc)
        chance = 0.25
        if has(TALENT_LOCKING):
            chance *= 1.0 + 0.50 * (max(0.0, min(100.0, sentry_crit)) / 100.0)
        p = share(chance * luck(now))
        when = now + SENTRY_FLIGHT
        if eng:  # dealt by a random sentry, untyped
            summon_hit("Ракеты турелей", missile_raw, when, p, attack=False, inc=sentry_inc)
        else:
            hit("Ракеты турелей", missile_kind(), missile_raw, 1.0, when, p)
        reset_missiles(when, p)
        burn(0, 0.20, when, p)

    def volley(now: float, n: float) -> None:
        per = n / targets
        for t in range(targets):
            hit("Homing Missiles", missile_kind(), missile_raw, 1.0, now, per)
            burn(t, 0.20, now, per)
        if not demo and nxt[B_ION] > now:  # Dynamic_CDR
            nxt[B_ION] = max(now, nxt[B_ION] - 0.40 * n)
        reset_missiles(now, n)

    def grenade(now: float) -> None:
        nonlocal ion_until
        raw = 60.0 + (1.20 * strength + 1.60 * intel)
        if nano:
            for g in goblins:
                goblin_mana(g, now)
                raw += g["mana"] * g["w"]
                g["mana"] = 0.0
            raw *= 1.05 + 0.006 * mastery
        if exo:
            raw *= 1.0 + 0.004 * strength
            raw *= 1.0 + 0.002 * intel
        if now < ion_until:
            raw *= 1.25
        for _t in range(targets):
            hit("Ion Grenade", _MAGIC, raw, 1.0, now, 1.0)
        ion_until = now + IONIZED

    def napalm_tick(now: float) -> None:
        for t in range(targets):
            mass, stacks = napalm[t].live(now)
            if mass > 0.0:
                raw = (5.0 + 0.25 * power) + (1.0 + 0.04 * power) * (stacks / mass)
                hit("Napalm", _PHYS, min(75.0 * LEVEL, raw), 1.0, now, mass)

    def rod(now: float) -> None:
        if has(TALENT_ROD):
            p = share(0.30 * luck(now))
            for _t in range(targets):
                hit("Lightning Rod", _MAGIC, 40.0 + (1.25 * strength + 1.25 * intel), 1.0, now, p)

    def item_effects(now: float) -> None:
        """Item effects of an attack (IsDamageAttack)."""
        recover(now)
        gain_mana(attack_mana_gain(stats))
        if stats["fire_orb"]:
            for _t in range(targets):
                hit("Всплеск огня", _PLAIN, 20.0 + 0.35 * stats["str"], 1.0, now, 1.0)
        if sulfuras is not None:
            if sulfuras.attack():
                for _t in range(targets):
                    hit("Sulfuras", _MAGIC, stats["str"], 1.0, now, 1.0)
            hit("Sulfuras (удар)", _ENH, power, 0.0, now, sulfuras_echo_chance(luck(now) - 1.0))

    def attack(now: float) -> None:
        nonlocal wrist
        burn(0, 0.35, now, 1.0)
        if has(TALENT_WRIST):
            wrist += 2.0 * share(0.33 * luck(now))
        if has(TALENT_OVERCLOCK):
            overclocked.maybe(now, OVERCLOCK_DUR, 0.0, share((0.30 if exo or now < ion_until else 0.20) * luck(now)))
        hit("Автоатака", _ATTACK, power, stats["attack_potency"], now, stats["auto_pct"])
        item_effects(now)
        if frenzy:
            procs.p = frenzy_chance(luck(now) - 1.0)
        procs.on_attack(now, stats["crit"])

    def attack_interval(now: float) -> float:
        speed = stats["attack_speed"] + procs.bonus(now)
        if has(TALENT_OVERCLOCK):
            speed += OVERCLOCK_AS * overclocked.mass(now)
        speed = min(4.0, max(-0.8, speed))
        return SWING * (1.20 if stats["galactic"] else 1.0) / (1.0 + speed)

    def unit_swing(base: float, unit: dict, now: float) -> float:
        return base / (1.0 + (stats["summon_speed"] + (OVERCLOCK_AS if unit["oc"] > now else 0.0)))

    flat = (0.0, (5.0 if wears(ITEM_WELDING) else 0.0) + (3.0 if has(TALENT_PRODUCTION) else 0.0),
            1.0 if has(TALENT_TURRET) else 0.0, 3.0 if has(TALENT_CORE) else 0.0, 0.0, 2.0 if has(TALENT_REPAIR) else 0.0)
    sentry_max = 3 if has(TALENT_TURRET) else 2
    next_attack = 0.0
    busy = 0.0
    clock = 0.0
    tick_at = 1.0
    far = FIGHT * 10.0
    guard = 0
    while True:
        guard += 1
        if guard > 400000:
            break
        attack_at = max(next_attack, busy, clock)
        cast_at = far
        choice = -1
        for b in range(6):
            if ((b == B_EXO and (not use_exo or exo)) or (b == B_FACTORY and factory_left)
                    or (b == B_SENTRY and len(sentries) >= sentry_max) or (b == B_ION and demo)
                    or (b == B_REINFORCE and (demo or not goblins))):
                continue
            ready = max(nxt[b], busy, clock)
            if ready < cast_at - 1e-9:
                cast_at, choice = ready, b
        unit_at, unit = far, None
        for u in goblins:
            at = min(u["next"], u["die"])
            if at < unit_at:
                unit_at, unit = at, u
        for u in sentries:
            at = min(u["next"], u["die"])
            if at < unit_at:
                unit_at, unit = at, u
        spawn_at = factory_at if factory_left else far
        volley_at = volleys[0][0] if volleys else far
        grenade_at = grenades[0] if grenades else far
        moment = min(attack_at, cast_at, unit_at, spawn_at, volley_at, grenade_at, tick_at)
        if moment >= FIGHT:
            break
        clock = moment
        if moment == spawn_at:
            spawn(moment, GOBLIN_LIFE, 1.0)
            factory_left -= 1
            factory_at = moment + FACTORY_EVERY
            continue
        if moment == volley_at:
            _at, n = volleys.pop(0)
            volley(moment, n)
            continue
        if moment == grenade_at:
            grenades.pop(0)
            grenade(moment)
            continue
        if moment == tick_at:
            # Napalm every second; the goblins Master Engineer built in the last second
            napalm_tick(moment)
            weight = min(eng_mass, ENGINEER_CAP - sum(u["w"] for u in goblins))
            eng_mass = 0.0
            if weight > 1e-12:
                spawn(moment, ENGINEER_LIFE, weight)
            tick_at = moment + 1.0
            continue
        if unit is not None and moment == unit_at:
            group = goblins if "w" in unit else sentries
            if unit["die"] <= unit["next"]:
                group.remove(unit)
                mech_death(unit.get("w", 1.0), moment)
            elif group is goblins:
                goblin_attack(unit, moment)
                if demo:
                    group.remove(unit)
                else:
                    unit["next"] = moment + unit_swing(GOBLIN_SWING, unit, moment)
            else:
                sentry_attack(unit, moment)
                unit["next"] = moment + unit_swing(SENTRY_SWING, unit, moment)
            continue
        if choice >= 0 and cast_at <= attack_at:
            if not pay(COST[choice], moment):
                nxt[choice] = moment + 0.25
                continue
            actions.append((moment, NAMES[choice]))
            if sulfuras is not None:
                sulfuras.cast()
            nxt[choice] = moment + _cooldown(BASE_CD[choice], stats, flat[choice])
            if choice == B_REINFORCE:  # Absk: instant, the attack goes on
                pct = 0.15 * (1.50 if has(TALENT_BATTERY) else 1.0)
                for g in goblins:
                    goblin_mana(g, moment)
                    g["mana"] = min(goblin_cap, g["mana"] + pct * goblin_cap)
                rod(moment)
                busy = moment + stats["cast_stun_lock"]
                next_attack = max(next_attack, busy)
                continue
            hit_at = moment + CAST_POINT
            busy = moment + cast_time + stats["cast_stun_lock"]
            if choice == B_EXO:
                exo = True
                if has(TALENT_DISCHARGE) and not discharged:
                    discharged = True
                    for _t in range(targets):
                        hit("Electric Discharge", _MAGIC, (100.0 + 4.0 * strength) * (1.0 + 0.01 * intel), 1.0, hit_at, 1.0)
                    ion_until = hit_at + IONIZED
            elif choice == B_FACTORY:
                factory_at = hit_at + FACTORY_EVERY
                factory_left = 6 if has(TALENT_PRODUCTION) else 5
            elif choice == B_SENTRY:
                sentries.append({"next": hit_at, "die": hit_at + SENTRY_LIFE, "oc": -1.0})
            elif choice == B_ION:
                # ASSUMPTION: thrown more than 200 away (PolledWait 0.70); the melee Exosuit 50 - 200 (0.35)
                grenades.append(hit_at + (0.35 if exo else 0.70))
            else:
                # launch 0.8 - 1.2 s (Rocketpack 0.4 - 0.8 s), flight 750 per second
                n = min(missile_cap, missile_base + wrist)
                wrist = 0.0
                delay = 0.6 if has(TALENT_ROCKETPACK) else 1.0
                volleys.append((hit_at + delay + (100.0 / 750.0 if exo else 600.0 / 750.0), n))
            rod(hit_at)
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
