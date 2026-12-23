"""Witch Doctor fight for Sunken City (map 2.5.2c triggers, 2026-12-23 rework; docs/witch_doctor.md).

Unit O00N: strength 10 + 1.0, agility 13 + 1.3, intellect 27 + 2.7 per level; Attribute Bonus A0PV rank 1 adds + 4 AGI and
+ 4 INT (green). White hit 10 + 1d1 = 11 plus 0.75 x INT (DCS), attack type Magic, ranged 800, cooldown 2.00. Primary INT.
Ability rank 1. Spec level on A0J8: 1 Voodoo (Voodoo Ward A0GO), 2 Poison (Poison Ward A0LS).

Damage kinds: attacks have no damage type; Poison Dart is a code attack (Chaos, DISEASE: no item penetration, no per-damage
procs); Plague Toad is a Magical Type spell of the hero; the proc of the Poison Ward is untyped DISEASE damage of the hero.
Vile Spiders, Cobras / Tiki Masks, the Possessed Soul, Noxious Venom and Addling Toads are damage of the player's units.
Chances are expected values: a proc deals its probability, Noxious Venom is a distribution of expiry times per target;
Cobras and Spiders of the Poison Ward and Addling Toads arrive once per second with their expected mass.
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

WHITE_STR = int(10 + (LEVEL - 1) * 1.0)  # O00N ustr/ustp
WHITE_AGI = int(13 + (LEVEL - 1) * 1.3)  # uagi/uagp
WHITE_INT = int(27 + (LEVEL - 1) * 2.7)  # uint/uinp
BASE_STR = WHITE_STR
BASE_AGI = WHITE_AGI + 4  # A0PV L1 Iagi
BASE_INT = WHITE_INT + 4  # A0PV L1 Iint
WHITE_BASE = 11.0  # O00N ua1b 10 + 1d1
SWING = 2.0  # O00N ua1c
BASE_MANA = 175.0
BASE_HP = 230.0

SPECS = ("voodoo", "poison")
HERO_CLASS = "WitchDoctor"
RANK = 1

TALENT_TIKI_ARMY = "I0M5"
TALENT_HEX = "I0M8"
TALENT_WIDOW_VENOM = "I0MH"
TALENT_POISON_DART = "I0FN"
TALENT_ADDLING_TOAD = "I0A4"
TALENT_RAVENOUS_SPIRIT = "I0FM"
TALENT_JUNGLE_FORTITUDE = "I0BA"
TALENT_GRAVE_INJUSTICE = "I013"
TALENT_VENOM_RUSH = "I0AK"
TALENT_TRIBAL_WARDING = "I012"
TALENT_MUTATED_TOADS = "I0M7"
TALENT_SPIRITS_UNBOUND = "I00A"
TALENT_TOXIC_BITE = "I0RM"
TALENT_GRASP = "I0RN"
TALENT_SOUL_BIND = "I0RL"
TALENT_SPIRITUAL_TOUCH = "I0M6"
TALENT_SUPERSTITION = "I0MG"
TALENT_HORRIFY = "I09P"
TALENT_NEXT_PAGE = "I0MD"
TALENT_PREV_PAGE = "I0MC"

TALENTS = {
    TALENT_TIKI_ARMY: "Tiki Army",
    TALENT_HEX: "Hex",
    TALENT_WIDOW_VENOM: "Widow Venom",
    TALENT_POISON_DART: "Poison Dart",
    TALENT_ADDLING_TOAD: "Addling Toad",
    TALENT_RAVENOUS_SPIRIT: "Ravenous Spirit",
    TALENT_JUNGLE_FORTITUDE: "Jungle Fortitude",
    TALENT_GRAVE_INJUSTICE: "Grave Injustice",
    TALENT_VENOM_RUSH: "Venom Rush",
    TALENT_TRIBAL_WARDING: "Tribal Warding",
    TALENT_MUTATED_TOADS: "Mutated Toads",
    TALENT_SPIRITS_UNBOUND: "Spirits Unbound",
    TALENT_TOXIC_BITE: "Toxic Bite",
    TALENT_GRASP: "Grasp of the Shadowlands",
    TALENT_SOUL_BIND: "Soul Bind",
    TALENT_SPIRITUAL_TOUCH: "Spiritual Touch",
}

# Superstition, Horrify: only defence; pages are UI
IGNORED_TALENTS = frozenset({TALENT_SUPERSTITION, TALENT_HORRIFY, TALENT_NEXT_PAGE, TALENT_PREV_PAGE})

SPIDER_LIFE, COBRA_LIFE, WARD_LIFE = 12.0, 20.0, 12.0
UNIT_SWING = 1.5  # n022, n04C, n03J ua1c
SPIDER_MANA = 60.0  # n022 umpm; no regeneration in the data
VENOM_CD, VENOM_COST, VENOM_DUR = 2.0, 30.0, 4.0  # A0PL -> B082
SOUL_DUR = 12.0  # A0PJ
# the Possessed Soul copies its target's attack: the median of the 111 monsters placed on the map (ua1b + dice, ua1c)
SOUL_RAW, SOUL_SWING = 110.0, 1.30
DART_PERIOD, DART_FIRST = 3.0, 1.5  # the timer always runs: its phase at the start of the fight is random
TOAD_DELAY = 0.5  # assumption: the pack stands next to the hero

ITEM_BLACK_TOAD = "I0RO"  # its - 0.5 s lands on Soul Harvest
ITEM_WEBMASTER = "I0RP"  # + 1 Vile Spider
ITEM_IDOL = "I0RQ"  # Healing Mantra
ITEM_EREDAR = "I0RR"  # Soul Possession - 6 s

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
_ATTACK = 0  # IsDamageAttack
_MAGIC = 2  # Magical Type spell
_PLAIN = 3  # untyped spell: the Poison Ward's proc, the Fire Orb splash
_ENH = 4  # DAMAGE_TYPE_ENHANCED: armour only (the Sulfuras echo)

NAMES = ("Poison Ward", "Vile Spider", "Plague Toad", "Soul Possession", "Voodoo Ward")
B_WARD, B_SPIDER, B_TOAD, B_SOUL, B_VOODOO = range(5)
BASE_CD = (12.0, 12.0, 5.5, 25.0, 12.0)
COST = (30.0, 30.0, 20.0, 40.0, 30.0)
SPIDER, COBRA = 0, 1

# (Soul Possession, Vile Spider before Plague Toad). Measured with the exact kernel on 4000 random builds per spec: fights without
# Soul Possession are never better by more than 1.3%
POLICIES = {spec: ((True, False), (True, True)) for spec in SPECS}

def simulate(build: Build, targets: int = 5, spec: str = "voodoo") -> Report:
    """Best of the spec's policies."""
    best = None
    for policy in POLICIES[spec]:
        report = _simulate(build, targets, spec, policy)
        if best is None or report.dps > best.dps + 1e-9:
            best = report
    return best


def _simulate(build: Build, targets: int, spec: str, policy: tuple) -> Report:
    use_soul, spider_first = policy
    if spec not in SPECS:
        raise ValueError(spec)
    if targets < 1:
        raise ValueError(targets)
    stats = stats_of(build)
    has = lambda code: _has(build, code)  # noqa: E731
    wears = lambda code: _wears(build, code)  # noqa: E731
    poison = spec == "poison"
    intel = float(int(stats["int"]))  # GetHeroStatBJ is an integer
    agi = float(int(stats["agi"]))
    luck = 1.0 + stats["luck"]
    mana_max = stats["mana_max"]
    potency = stats["potency"]
    power = WHITE_BASE + 0.75 * intel + stats["damage"]  # DCS
    taken0 = armor_taken(DUMMY_ARMOR)
    taken_pen = armor_taken(DUMMY_ARMOR - stats["armor_pen"])
    pet = 1.0 + stats["pet_damage"] + (0.006 * agi if has(TALENT_JUNGLE_FORTITUDE) else 0.0)
    toad_mult = 1.15 if has(TALENT_MUTATED_TOADS) else 1.0
    cap = 8.0 if has(TALENT_TIKI_ARMY) else 6.0
    crit_share = max(0.0, min(100.0, stats["crit"])) / 100.0
    dart = has(TALENT_POISON_DART)
    use_voodoo = not poison and has(TALENT_TRIBAL_WARDING)

    sources = Ledger({
        "Автоатака": 0.0,
        "Plague Toad": 0.0,
        "Vile Spider": 0.0,
        "Noxious Venom": 0.0,
        "Toxic Bite": 0.0,
        "Одержимая душа": 0.0,
        "Poison Ward": 0.0,
        "Кобры": 0.0,
        "Poison Dart": 0.0,
        "Addling Toad": 0.0,
    })
    procs = attack_procs(build, stats, stats["luck"])
    actions: list[tuple[float, str]] = []
    mana = mana_max
    mana_time = 0.0
    sulfuras = Sulfuras() if _wears(build, "I0BR") else None
    cast_time = CAST_POINT + CAST_BACKSWING

    venom = [_Buff() for _ in range(targets)]
    soul_until, soul_next = -1.0, 0.0
    wards: list[float] = []  # expiry times
    units: list[dict] = []
    toad_base = 50.0 + 2.0 * intel  # PlagueToad_BaseDmg before the first Plague Toad
    toad_at = FIGHT * 10.0
    dart_at = DART_FIRST if dart else FIGHT * 10.0
    addling = spider_mass = cobra_mass = 0.0
    nxt = [0.0] * 5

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

    def mastery_now() -> float:
        """Spirits Unbound: + 15 at 75% mana (Mastery_Tooltip)."""
        return stats["mastery"] + (15.0 if has(TALENT_SPIRITS_UNBOUND) and mana >= 0.75 * mana_max else 0.0)

    def infected(t: int, now: float) -> float:
        return min(1.0, venom[t].mass(now))

    def pool(t: int, now: float) -> float:
        """DamageIncrease entries of the target: Hex (4% + 2% per buff), Grasp of the Shadowlands (aura B028)."""
        value = 0.0
        souled = 1.0 if t == 0 and now < soul_until else 0.0
        grasp = has(TALENT_GRASP)
        if has(TALENT_HEX):
            value += 0.04 + 0.02 * (infected(t, now) + souled + (1.0 if grasp else 0.0))
        if grasp:
            value += 0.12 if souled else 0.07
        return value

    def strike(name: str, kind: int, raw: float, pot_scale: float, now: float, t: int, count: float,
               chaos: bool = False) -> float:
        """Expected damage of one instance of the Witch Doctor on target t, added count times; no class procs."""
        if now >= FIGHT or count <= 0.0:
            return 0.0
        if kind == _ENH:
            dealt = raw * taken0
            sources.add_exec(name, dealt * count, now, 1.0)
            return dealt
        amount = (raw + potency * pot_scale) * (1.0 + pool(t, now))
        if kind == _MAGIC:
            bonus = 1.0 + stats["magic_add"]
            if stats["sulfuron"]:
                bonus += 0.13 + 0.25 * target_hp(now)
            if stats["spellbinder"]:
                bonus += 0.05 + 0.005 * mastery_now()
            amount *= bonus
        elif kind == _ATTACK:
            amount *= 1.0 + (0.18 if stats["aruzal"] and target_hp(now) <= 0.25 else 0.0)
        if stats["glass"]:
            amount *= 1.15
        if chaos:
            amount *= CHAOS_UNARMORED
        if kind == _ATTACK or (kind == _MAGIC and stats["spell_crit"]):
            mult = (2.0 if kind == _ATTACK else stats["spell_mult"]) + stats["rating"]
            amount *= 1.0 + crit_share * (mult - 1.0)
        dealt = amount * (taken_pen if kind == _ATTACK and not chaos else taken0)  # DISEASE: no item penetration
        sources.add_exec(name, dealt * count, now, 1.0)
        if stats["damage_mana_pct"]:
            gain_mana(stats["damage_mana_pct"] * mana_max * count)
        return dealt

    def owner_procs(now: float, t: int, count: float, unit: int) -> None:
        """PreDamage_Heroes: every damage of the player that is not DISEASE; unit 0 the hero, 1 a unit, 2 Spider or Soul."""
        nonlocal addling, dart_at, spider_mass, cobra_mass
        if now >= FIGHT or count <= 0.0:
            return
        if unit and has(TALENT_ADDLING_TOAD):
            addling += count * share((0.05 if unit == 2 else 0.025) * luck)
        if dart and dart_at > now:
            dart_at = max(now + 0.01, dart_at - 0.5 * count * share(0.10 * luck))
        live = 0
        if poison:  # PoisonWard_Group
            for end in wards:
                if end > now:
                    live += 1
        if live:
            cobras = cobra_mass
            for u in units:
                if u["kind"] == COBRA and u["die"] > now:
                    cobras += u["w"]
            chance = 0.03 * (1.5 - 0.5 * share(cobras - 4.0)) * (1.3 if unit and has(TALENT_VENOM_RUSH) else 1.0)
            p = count * live * share(chance * luck)
            strike("Poison Ward", _PLAIN, 50.0 + (0.10 * mana_max + intel), 1.0, now, t, p)
            bite = share((5.0 + 0.40 * mastery_now()) / 100.0)
            spider_mass += p * bite
            cobra_mass += p * (1.0 - bite) * share(cap - cobras)

    def hit(name: str, kind: int, raw: float, pot_scale: float, now: float, t: int, count: float) -> float:
        dealt = strike(name, kind, raw, pot_scale, now, t, count)
        owner_procs(now, t, count, 0)
        return dealt

    def summon_hit(name: str, raw: float, now: float, t: int, count: float, *, attack: bool, unit: int,
                   inc: float = 0.0, mult: float = 1.0, wild: float = 0.0) -> None:
        """Damage of a unit of the player: Potency (Predaplant Thorn x 2 on attacks), Pet Damage, the DamageIncrease entries;
        unit 0 = a toad (1 life: no procs), wild = Mark of the Wild's + 7 crit for units without mana."""
        if now >= FIGHT or count <= 0.0:
            return
        amount = (raw + potency * (stats["attack_potency"] if attack else 1.0)) * pet
        total = 1.0 + inc + pool(t, now)
        if stats["motw"]:
            total += 0.18
        if attack:
            total += stats["summon_fury"]
        amount *= total * mult
        if stats["glass"]:
            amount *= 1.15
        if attack:
            c = max(0.0, min(100.0, stats["summon_crit"] + (wild if stats["motw"] else 0.0))) / 100.0
            amount *= 1.0 + c * (1.0 + stats["summon_rating"])
        dealt = amount * taken0
        sources.add_exec(name, dealt * count, now, 1.0)
        if unit == 0:
            return
        if stats["skyfeather"]:
            recover(now)
            gain_mana(0.01 * dealt * (1.0 + 0.01 * (mana_max / 25.0)) * count)
        owner_procs(now, t, count, unit)

    def noxious(name: str, now: float, t: int, count: float) -> None:
        """Noxious_Venom_Damage: a random unit of VileSpider_Group (the live Spiders and the dummy n01F) deals it."""
        live = 0.0
        for u in units:
            if u["kind"] == SPIDER and u["die"] > now:
                live += u["w"]
        part = live / (live + 1.0)
        raw = 5.0 * RANK + agi
        summon_hit(name, raw, now, t, count * part, attack=False, unit=2)
        summon_hit(name, raw, now, t, count * (1.0 - part), attack=False, unit=1)

    def spawn(kind: int, now: float, w: float) -> None:
        if kind == SPIDER:
            raw, life = 3.0 + int(4.0 * RANK + 0.20 * power) + 1.0, SPIDER_LIFE
        else:
            raw, life = 4.0 + int((0.18 if has(TALENT_TIKI_ARMY) else 0.10) * power) + 1.0, COBRA_LIFE
        units.append({"kind": kind, "next": now, "die": now + life, "w": w, "raw": raw,
                      "mana": SPIDER_MANA + (40.0 if stats["motw"] else 0.0), "venom": now})

    def grave(now: float, part: float, w: float) -> None:
        """Grave Injustice: the remaining cooldowns - 3% per death, - 6% for a Spider or a Soul."""
        if not has(TALENT_GRAVE_INJUSTICE):
            return
        keep = 1.0
        while w >= 1.0:
            keep *= 1.0 - part
            w -= 1.0
        keep *= 1.0 - part * w
        for b in range(5):
            if nxt[b] > now:
                nxt[b] = now + (nxt[b] - now) * keep

    def warded(now: float) -> float:
        """Tribal Aura B085: + 16% attack speed near a ward."""
        if has(TALENT_TRIBAL_WARDING):
            for end in wards:
                if end > now:
                    return 0.16
        return 0.0

    def unit_swing(now: float) -> float:
        return UNIT_SWING / (1.0 + (stats["summon_speed"] + warded(now)))

    def cast_venom(u: dict, now: float) -> None:
        """Noxious Venom A0PL of a Spider: prefers the targets without it (the least remaining time)."""
        rest = u["w"]
        while rest > 1e-12:
            q = min(1.0, rest)
            best, low = 0, 0.0
            for t in range(targets):
                left = 0.0
                for expiry, m in zip(venom[t].e, venom[t].m):
                    if now <= expiry:
                        left += m * (expiry - now)
                if t == 0 or left < low:
                    best, low = t, left
            venom[best].maybe(now, VENOM_DUR, q, q)
            rest -= q

    def fire_dart(now: float) -> None:
        clean, none = 0.0, 1.0
        masses = [infected(t, now) for t in range(targets)]
        for m in masses:
            clean += 1.0 - m
            none *= m
        for t in range(targets):
            w = none / targets
            if clean > 1e-12:
                w += (1.0 - none) * (1.0 - masses[t]) / clean
            strike("Poison Dart", _ATTACK, power + 0.75 * agi, stats["attack_potency"], now, t, w, True)
            venom[t].maybe(now, VENOM_DUR, share(w), share(w))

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
            hit("Sulfuras (удар)", _ENH, power, 0.0, now, 0, sulfuras_echo_chance(stats["luck"]))

    order = (B_WARD, B_VOODOO) + ((B_SPIDER, B_TOAD) if spider_first else (B_TOAD, B_SPIDER)) + (B_SOUL,)
    allowed = (poison, True, True, use_soul, use_voodoo)
    tick_at = 1.0  # Noxious_Venom: periodic 1 s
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
        free_at = max(busy, clock)
        attack_at = max(next_attack, free_at)
        cast_at = far
        choice = -1
        for b in order:
            if not allowed[b]:
                continue
            ready = max(nxt[b], free_at)
            if ready < cast_at - 1e-9:
                cast_at, choice = ready, b
        unit_at = venom_at = far
        unit = caster = None
        for u in units:
            at = min(u["next"], u["die"])
            if at < unit_at:
                unit_at, unit = at, u
            if u["kind"] == SPIDER and u["mana"] >= VENOM_COST and u["venom"] < u["die"] and u["venom"] < venom_at:
                venom_at, caster = u["venom"], u
        ward_at = far
        for end in wards:
            ward_at = min(ward_at, end)
        soul_at = min(soul_next, soul_until) if soul_until > 0.0 else far
        moment = min(attack_at, cast_at, unit_at, venom_at, ward_at, soul_at, toad_at, dart_at, tick_at, flush_at)
        if moment >= FIGHT:
            break
        clock = moment
        if moment == ward_at:
            wards.remove(ward_at)
            grave(moment, 0.03, 1.0)
            continue
        if moment == toad_at:
            toad_at = far
            for t in range(targets):  # one toad per enemy, each bursts on the whole pack
                hit("Plague Toad", _MAGIC, toad_base * toad_mult / targets, 1.0, moment, t, float(targets))
            continue
        if moment == tick_at:
            tick_at = moment + 1.0
            twice = 1.0 + (share(0.25 * luck) if has(TALENT_WIDOW_VENOM) else 0.0)
            for t in range(targets):
                noxious("Noxious Venom", moment, t, infected(t, moment) * twice)
            continue
        if moment == dart_at:
            dart_at = moment + DART_PERIOD
            fire_dart(moment)
            continue
        if moment == flush_at:
            flush_at = moment + 1.0
            toads, w, c = addling, spider_mass, cobra_mass
            addling = spider_mass = cobra_mass = 0.0
            if w > 1e-12:
                spawn(SPIDER, moment, w)
            if c > 1e-12:
                spawn(COBRA, moment, c)
            if toads > 1e-12:
                for t in range(targets):
                    summon_hit("Addling Toad", toad_base * toad_mult, moment, t, toads, attack=False, unit=0)
            continue
        if caster is not None and moment == venom_at:
            caster["mana"] -= VENOM_COST
            caster["venom"] = moment + VENOM_CD
            caster["next"] = max(caster["next"], moment + CAST_POINT)
            cast_venom(caster, moment)
            continue
        if moment == soul_at:
            if soul_until <= soul_next:
                soul_until = -1.0
                grave(moment, 0.06, 1.0)
            else:
                summon_hit("Одержимая душа", SOUL_RAW, moment, 0, 1.0, attack=True, unit=2, mult=0.50, wild=7.0,
                           inc=0.20 if has(TALENT_SOUL_BIND) else 0.0)
                speed = stats["summon_speed"] + warded(moment) + (0.50 if has(TALENT_RAVENOUS_SPIRIT) else 0.0)
                soul_next = moment + SOUL_SWING / (1.0 + speed)
            continue
        if unit is not None and moment == unit_at:
            if unit["die"] <= unit["next"]:
                units.remove(unit)
                grave(moment, 0.06 if unit["kind"] == SPIDER else 0.03, unit["w"])
                continue
            if unit["kind"] == SPIDER:
                summon_hit("Vile Spider", unit["raw"], moment, 0, unit["w"], attack=True, unit=2)
                if has(TALENT_TOXIC_BITE):
                    unit["mana"] = min(SPIDER_MANA + (40.0 if stats["motw"] else 0.0), unit["mana"] + 3.0)
                    noxious("Toxic Bite", moment, 0, unit["w"] * infected(0, moment))
            else:
                summon_hit("Кобры", unit["raw"], moment, 0, unit["w"], attack=True, unit=1, wild=7.0,
                           mult=CHAOS_UNARMORED if has(TALENT_TIKI_ARMY) else 1.0)
            unit["next"] = moment + unit_swing(moment)
            continue
        if choice >= 0 and cast_at <= attack_at:
            if not pay(COST[choice], moment):
                nxt[choice] = moment + 0.25
                continue
            actions.append((moment, NAMES[choice]))
            instant = choice == B_TOAD  # AOwk
            hit_at = moment if instant else moment + CAST_POINT
            busy = (moment if instant else moment + cast_time) + stats["cast_stun_lock"]
            if sulfuras is not None:
                sulfuras.cast()
            nxt[choice] = moment + _cooldown(BASE_CD[choice], stats, 6.0 if choice == B_SOUL and wears(ITEM_EREDAR) else 0.0)
            if choice == B_TOAD:
                toad_base = 20.0 + 60.0 * RANK + 1.65 * intel
                toad_at = hit_at + TOAD_DELAY
            elif choice == B_SPIDER:
                spawn(SPIDER, hit_at, 3.0 if wears(ITEM_WEBMASTER) else 2.0)
            elif choice == B_SOUL:
                soul_next, soul_until = hit_at, hit_at + SOUL_DUR + (4.0 if has(TALENT_SOUL_BIND) else 0.0)
            else:
                wards.append(hit_at + WARD_LIFE)
            next_attack = max(next_attack, busy)
            continue
        hit("Автоатака", _ATTACK, power, stats["attack_potency"], moment, 0, stats["auto_pct"])
        item_effects(moment)
        procs.on_attack(moment, stats["crit"])
        speed = min(4.0, max(-0.8, stats["attack_speed"] + procs.bonus(moment) + warded(moment)))
        next_attack = moment + SWING * (1.20 if stats["galactic"] else 1.0) / (1.0 + speed)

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
