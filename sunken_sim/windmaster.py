"""Windmaster fight for Sunken City (map 2.5.2c triggers, 2026-12-23 rework; docs/windmaster.md).

Unit O00Y: strength 13 + 1.2, agility 26 + 2.6, intellect 11 + 1.1 per level; Attribute Bonus A0PW rank 1 adds + 4 STR and
+ 4 AGI (green). White hit 35 + 1d1 = 36 plus 0.75 x AGI (DCS), + 2 per Tornado stack (A078), siege, melee, cooldown 1.60.
Primary AGI. Ability rank 1. Spec level on A0CC: 1 Upheaval, 2 Storm, 3 Combat.

Damage kinds: attacks (Skyslash outside Storm, the Piercing Gust procs of Windstorm, Hurricane's Cyclones are code attacks)
have no damage type, crit and take the armour penetration; Tornado, Lightning Rush, Cyclone, Stormrage, Illusions, Storm's
Skyslash and Windstorm are Physical Type spells; Windstorm outside Storm and Charged Blade are untyped spells.
Chances are expected values: a proc deals its probability; the 1 s cooldown of the Cyclone and Charged Blade dummies and
Shredding Wind are distributions of expiry times; Cyclones and Illusions land on a 0.25 s grid with their expected mass.
Upheaval's resets of Windstorm decide the whole rotation: the fight is averaged over the four stratified runs of QUANTILES, in which
the i-th reset comes when the chance that none has come yet falls to a fixed quantile.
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

WHITE_STR = int(13 + (LEVEL - 1) * 1.2)  # O00Y ustr/ustp
WHITE_AGI = int(26 + (LEVEL - 1) * 2.6)  # uagi/uagp
WHITE_INT = int(11 + (LEVEL - 1) * 1.1)  # uint/uinp
BASE_STR = WHITE_STR + 4  # A0PW L1 Istr
BASE_AGI = WHITE_AGI + 4  # A0PW L1 Iagi
BASE_INT = WHITE_INT
WHITE_BASE = 36.0  # O00Y ua1b 35 + 1d1
SWING = 1.60  # O00Y ua1c
BASE_MANA = 120.0
BASE_HP = 250.0

SPECS = ("upheaval", "storm", "combat")
HERO_CLASS = "Windmaster"
RANK = 1

TALENT_BALANCED_BLADE = "I0DU"
TALENT_RAGING_STORM = "I0L5"
TALENT_WIND_SHIFT = "I09N"
TALENT_SKYFURY = "I0L4"
TALENT_WINDFLOW = "I0L7"
TALENT_SHREDDING_WIND = "I0JG"
TALENT_MISTRAL = "I0L3"
TALENT_STORMRAGE = "I0L6"
TALENT_WINTERGRASP = "I03S"
TALENT_GATHERING_STORM = "I0MP"
TALENT_CHARGED_BLADE = "I0MK"
TALENT_CHILLING_WINDS = "I0OE"
TALENT_GREATER_TORNADO = "I0OB"
TALENT_ILLUSIONS = "I0OD"
TALENT_PIERCING_GUST = "I0DK"
TALENT_EYE_OF_THE_STORM = "I0GO"
TALENT_HURRICANE = "I03R"
TALENT_FURY = "I00M"
TALENT_NEXT_PAGE = "I0MD"
TALENT_PREV_PAGE = "I0MC"

TALENTS = {
    TALENT_BALANCED_BLADE: "Balanced Blade",
    TALENT_RAGING_STORM: "Raging Storm",
    TALENT_WIND_SHIFT: "Wind Shift",
    TALENT_SKYFURY: "Skyfury",
    TALENT_WINDFLOW: "Windflow",
    TALENT_SHREDDING_WIND: "Shredding Wind",
    TALENT_MISTRAL: "Mistral Strikes",
    TALENT_STORMRAGE: "Stormrage",
    TALENT_WINTERGRASP: "Wintergrasp",
    TALENT_GATHERING_STORM: "Gathering Storm",
    TALENT_CHARGED_BLADE: "Charged Blade",
    TALENT_CHILLING_WINDS: "Chilling Winds",
    TALENT_GREATER_TORNADO: "Greater Tornado",
    TALENT_ILLUSIONS: "Illusions",
    TALENT_PIERCING_GUST: "Piercing Gust",
    TALENT_EYE_OF_THE_STORM: "Eye of the Storm",
    TALENT_HURRICANE: "Hurricane",
    TALENT_FURY: "Fury of the Storm Peaks",
}

# Pages are UI only. Wintergrasp (lifesteal, healing) pays only through items that read the hero's health.
IGNORED_TALENTS = frozenset({TALENT_NEXT_PAGE, TALENT_PREV_PAGE})

SKY_BUFF = 4.0  # A0KT B03L
TORNADO_MAX_STACKS = 12
WINDSTORM_DUR, WINDSTORM_PERIOD = 4.0, 0.5
WALK_DUR, WALK_FLAT = 10.0, 30.0 + 4.0 * LEVEL  # A0B8 B08H
RUSH_DELAY = 80.0 / 1200.0 + 0.15  # assumption: the hero stands 80 away
SHIFT_DUR, SHIFT_AS = 4.0, 0.40  # A00I B006
DUMMY_CD = 1.0  # A0OD on n061 (Cyclone), A00V on n062 (Charged Blade)
SHRED_DUR = 4.0  # A08Q B056, armour - 2
MISTRAL_CHILL, CHILLING_CHILL = 4.0, 3.0
GRID = 0.25  # Cyclones land 0.17 s after the proc, Illusions strike 0.33 s after the cast
# Upheaval's runs: the chance that no reset has come yet, at which the i-th reset (row) of each run (column) comes. Every
# row is a stratified sample of (0, 1); the table was fitted on 24 builds to runs with 300 random samples and checked on 60
# others: mean error 0.5%, rms 1.4%, at most 3.4% (a plain golden-ratio table: rms 5.8%)
QUANTILES = (
    (0.369, 0.028, 0.625, 0.9), (0.875, 0.625, 0.161, 0.435), (0.625, 0.82, 0.125, 0.375),
    (0.625, 0.375, 0.875, 0.235), (0.875, 0.375, 0.125, 0.625), (0.625, 0.875, 0.064, 0.375),
    (0.625, 0.875, 0.375, 0.125), (0.875, 0.125, 0.375, 0.625), (0.875, 0.625, 0.375, 0.125),
    (0.125, 0.375, 0.875, 0.625),
)

ITEM_STORMWEAVER = "I0RH"  # Charged Blade
ITEM_WARBEADS = "I0RI"  # Windstorm + 20% tick rate
ITEM_SKYWRATH = "I0RJ"  # Tornado: 50% x Luck, Skyslash - 0.3 s
ITEM_WINDWALKER = "I0RK"  # Lightning Rush x 1.25

GLYPH_UNSEALED = "I0AV"
GLYPH_GLASS = "I0JA"
GLYPH_FORTITUDE = "I07B"
GLYPH_SUPREMACY = "I0EK"
GLYPH_ANIMOSITY = "I0HC"
GLYPH_MINDHASTE = "I0OF"
GLYPH_FORTUNE = "I0EJ"
GLYPH_BATTLE_FRENZY = "I0GZ"
FIRE_ORB = "I07O"
FROST_ORB = "I0NS"
GALACTIC_FURY = "I0JO"
SULFURON_GLOVES = "I0QT"
SPELLBINDER = "tlum"
ARUZAL = "I052"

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
    if _has(build, GLYPH_FORTITUDE):
        agility += 4 + 2 * LEVEL  # Acquire_Glyph: the primary attribute
    if _has(build, TALENT_FURY):
        mastery += 10.0
    if _has(build, TALENT_BALANCED_BLADE):
        armor_pen += 2.0
        rating += 0.25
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
        "luck": luck,
        "mana_max": mana_max,
        "mana_regen": regen,
        "cast_stun_lock": cast_stun_lock,
        "hp": hp,
        **passive,
    }


def _cooldown(base: float, haste: float, stats: dict, flat: float) -> float:
    return max(0.5, (base * stats["cd_temp"] - stats["flat_cdr"] - flat) / (1.0 + haste))


# damage kinds
_ATTACK = 0  # IsDamageAttack
_PHYS = 1  # Physical Type spell
_MAGIC = 2  # Magical Type spell: the Sulfuras splash
_PLAIN = 3  # untyped spell: Windstorm outside Storm, Charged Blade, the Fire Orb splash
_ENH = 4  # DAMAGE_TYPE_ENHANCED: armour only (the Sulfuras echo)

NAMES = ("Wind Walk", "Tornado", "Skyslash", "Lightning Rush", "Windstorm", "Storm Cloud")
B_WALK, B_TORNADO, B_SKY, B_RUSH, B_STORM, B_CLOUD = range(6)
BASE_CD = (35.0, 12.0, 6.0, 9.0, 12.0, 3.0)
COST = (35.0, 20.0, 10.0, 15.0, 20.0, 0.0)

# (Windstorm before the other spells, Windstorm waits for the attack that uses Skyslash). Measured with the exact kernel on
# 4000 random builds per spec against all four combinations: mean loss below 0.001%
POLICIES = {
    "upheaval": ((False, True), (True, True), (False, False)),
    "storm": ((False, True), (False, False), (True, False)),
    "combat": ((False, False),),
}

def simulate(build: Build, targets: int = 5, spec: str = "upheaval") -> Report:
    """Best of the spec's policies."""
    best = None
    for policy in POLICIES[spec]:
        report = _simulate(build, targets, spec, policy)
        if best is None or report.dps > best.dps + 1e-9:
            best = report
    return best


def _simulate(build: Build, targets: int, spec: str, policy: tuple) -> Report:
    storm_first, hold = policy
    if spec not in SPECS:
        raise ValueError(spec)
    if targets < 1:
        raise ValueError(targets)
    stats = stats_of(build)
    has = lambda code: _has(build, code)  # noqa: E731
    wears = lambda code: _wears(build, code)  # noqa: E731
    upheaval, storm, combat = spec == "upheaval", spec == "storm", spec == "combat"
    agi = float(int(stats["agi"]))  # GetHeroStatBJ is an integer
    mastery = stats["mastery"]
    luck = 1.0 + stats["luck"]
    mana_max = stats["mana_max"]
    potency = stats["potency"]
    pen = stats["armor_pen"]
    white = WHITE_BASE + 0.75 * agi + stats["damage"]
    crit_stat = stats["crit"] + (5.0 + 0.5 * mastery if combat else 0.0)
    charged = has(TALENT_CHARGED_BLADE) or wears(ITEM_STORMWEAVER)
    illusions = has(TALENT_ILLUSIONS)
    use_cloud = illusions or stats["cast_stun_lock"] == 0.0
    sources = Ledger({
        "Автоатака": 0.0,
        "Skyslash": 0.0,
        "Tornado": 0.0,
        "Lightning Rush": 0.0,
        "Windstorm": 0.0,
        "Windstorm (атаки)": 0.0,
        "Cyclone": 0.0,
        "Cyclone (атаки)": 0.0,
        "Stormrage": 0.0,
        "Illusions": 0.0,
        "Charged Blade": 0.0,
    })
    actions: list[tuple[float, str]] = []
    cast_time = CAST_POINT + CAST_BACKSWING
    runs = len(QUANTILES[0]) if upheaval else 1

    def share(chance: float) -> float:
        return max(0.0, min(1.0, chance))

    mana = mana_time = 0.0
    for run in range(runs):
        procs = attack_procs(build, stats, stats["luck"])
        sulfuras = Sulfuras() if _wears(build, "I0BR") else None
        mana = mana_max
        mana_time = 0.0
        chill = [_Buff() for _ in range(targets)]
        shred = [_Buff() for _ in range(targets)]
        cyc_lock, blade_lock = _Buff(), _Buff()
        cyc_mass = 0.0
        ghost_new = ghost_old = 0.0  # Illusions on their way
        armed, armed_until = 0.0, -1.0  # Skyslash B03L: the share not used yet
        fury = 0.0  # Skyfury_Boo
        stacks = 0
        gathering = 0.0  # A03Z - 1
        rush_until = storm_until = walk_until = -1.0
        shift_until, shift_two, shift_one = -1.0, 0.0, 0.0  # Wind Shift: the chance that two / one attacks are left
        tick_at, tick_gap = 0.0, 0.0
        rush_at = FIGHT * 10.0
        tornados: list[list] = []  # [next bolt, end, bolts so far]
        nxt = [0.0] * 6
        alive, quantile, resets = 1.0, 0.0, 0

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

        def dcs() -> float:
            return white + 2.0 * stacks  # DCS_Other_Damage_Sources: Tornado_Stacks

        def taken(t: int, now: float, p: float) -> float:
            m = min(1.0, shred[t].mass(now))
            if m <= 0.0:
                return armor_taken(DUMMY_ARMOR - p)
            return (1.0 - m) * armor_taken(DUMMY_ARMOR - p) + m * armor_taken(DUMMY_ARMOR - p - 2.0)

        def crit_chance(now: float) -> float:
            return crit_stat + (20.0 if now < walk_until else 0.0)

        def crit_share(now: float) -> float:
            return max(0.0, min(100.0, crit_chance(now))) / 100.0

        def rating(now: float) -> float:
            over = crit_chance(now) - 100.0
            return stats["rating"] + (over / 100.0 if now < walk_until and over > 0.0 else 0.0)

        def attack_speed(now: float) -> float:
            speed = stats["attack_speed"] + procs.bonus(now)
            if now < rush_until:
                speed += 0.15 * (1.75 if has(TALENT_WINDFLOW) else 1.0)
            if has(TALENT_GATHERING_STORM):
                speed += 0.04 * gathering
            if now < shift_until:
                speed += SHIFT_AS * (shift_two + shift_one)
            return min(4.0, max(-0.8, speed))

        def cyclone(now: float, p: float) -> None:
            """carrionswarm order to the shared dummy with probability p: lost while it cools down."""
            nonlocal cyc_mass
            if p <= 0.0 or now >= FIGHT:
                return
            cyc_mass += p * (1.0 - min(1.0, cyc_lock.mass(now)))
            cyc_lock.maybe(now, DUMMY_CD, 0.0, p)

        def upheaval_roll(now: float, count: float) -> None:
            """PreDamage_Heroes: every damage of the Windmaster (Upheaval)."""
            nonlocal alive, resets
            if not upheaval:
                return
            cyclone(now, share(count * share(0.03 * luck)))
            if nxt[B_STORM] > now:
                alive *= 1.0 - share(count * share(0.035 * luck))
                if alive <= quantile:
                    nxt[B_STORM] = now
                    resets += 1

        def hit(name: str, kind: int, raw: float, pot_scale: float, now: float, t: int, count: float) -> float:
            """Expected damage of one instance of the Windmaster on target t, added count times."""
            if now >= FIGHT or count <= 0.0:
                return 0.0
            upheaval_roll(now, count)
            if kind == _ENH:
                dealt = raw * taken(t, now, 0.0)
                sources.add_exec(name, dealt * count, now, 1.0)
                return dealt
            amount = raw
            if kind == _ATTACK and now < walk_until:
                amount += WALK_FLAT
            amount += potency * pot_scale
            if kind == _MAGIC or kind == _PHYS:
                bonus = 1.0 + (stats["magic_add"] if kind == _MAGIC else stats["phys_add"])
                if stats["sulfuron"]:
                    bonus += 0.13 + 0.25 * target_hp(now)
                if kind == _MAGIC and stats["spellbinder"]:
                    bonus += 0.05 + 0.005 * mastery
                amount *= bonus
            elif kind == _ATTACK:
                inc = 1.0 + (0.18 if stats["aruzal"] and target_hp(now) <= 0.25 else 0.0)
                if has(TALENT_MISTRAL):
                    inc += 0.12 * min(1.0, chill[t].mass(now))
                amount *= inc
            if stats["glass"]:
                amount *= 1.15
            if kind == _ATTACK or (kind == _MAGIC and stats["spell_crit"]):
                mult = (2.0 if kind == _ATTACK else stats["spell_mult"]) + rating(now)
                amount *= 1.0 + crit_share(now) * (mult - 1.0)
            dealt = amount * taken(t, now, pen if kind == _ATTACK else 0.0)
            sources.add_exec(name, dealt * count, now, 1.0)
            if stats["damage_mana_pct"]:
                gain_mana(stats["damage_mana_pct"] * mana_max * count)
            return dealt

        def attack_core(now: float, t: int, w: float, dealt: float, melee: bool) -> None:
            """Class effects of an attack that happened with probability w (IsDamageAttack)."""
            nonlocal gathering
            if has(TALENT_GATHERING_STORM):
                gathering = min(10.0, gathering + w)
            if charged:
                p = w * share(0.15 * (2.0 if now < rush_until else 1.0) * luck)
                cast = p * (1.0 - min(1.0, blade_lock.mass(now)))
                blade_lock.maybe(now, DUMMY_CD, 0.0, p)
                for j in range(min(3, targets)):
                    hit("Charged Blade", _PLAIN, 0.5 * dealt, 1.0, now, (t + j) % targets, cast)
            if combat:
                c = crit_share(now)
                if not melee:  # Hurricane's melee type does not start another Cyclone
                    cyclone(now, w * ((1.0 - c) * share(0.30 * luck) + c * share(0.45 * luck)))
                if nxt[B_WALK] > now:
                    nxt[B_WALK] = max(now, nxt[B_WALK] - 0.5 * c * w)

        def on_attack(now: float, t: int, w: float, dealt: float, melee: bool) -> None:
            nonlocal armed, fury
            attack_core(now, t, w, dealt, melee)
            if armed <= 0.0 or now >= armed_until:
                return
            p = w * armed
            armed -= p
            raw = (60.0 + 40.0 * RANK) + 1.0 * dcs()
            if has(TALENT_SKYFURY):
                raw *= 1.10 + 0.90 * fury
                fury -= p * fury
            if storm:
                hit("Skyslash", _PHYS, raw * 1.25, 1.0, now, t, p)
                cyclone(now, p)
            else:
                slash = hit("Skyslash", _ATTACK, raw, stats["attack_potency"], now, t, p)
                attack_core(now, t, p, slash, False)
            if has(TALENT_MISTRAL):
                chill[t].maybe(now, MISTRAL_CHILL, p, p)

        def cyclone_land(now: float, w: float) -> None:
            power = dcs()
            raw = 40.0 + 0.40 * agi + 0.35 * power
            if has(TALENT_FURY):
                raw *= 1.0 + 0.004 * mastery
            h = share(0.30 * luck) if has(TALENT_HURRICANE) else 0.0
            for t in range(targets):
                hit("Cyclone", _PHYS, raw, 1.0, now, t, w * (1.0 - h))
                if h > 0.0:
                    dealt = hit("Cyclone (атаки)", _ATTACK, raw, stats["attack_potency"], now, t, w * h)
                    on_attack(now, t, w * h, dealt, True)
                if has(TALENT_STORMRAGE):
                    hit("Stormrage", _PHYS, 40.0 + 1.40 * power, 1.0, now, t, w * share(0.25 * luck))

        def windstorm_tick(now: float) -> None:
            power = dcs()
            strikes = 1.0 + (share(0.15 * luck) if has(TALENT_RAGING_STORM) else 0.0)
            gust = share(0.20 * luck) if has(TALENT_PIERCING_GUST) else 0.0
            wind = share(0.25 * luck) if has(TALENT_SHREDDING_WIND) else 0.0
            raw = (3.0 + 7.0 * LEVEL) + 0.60 * agi
            mult = 1.0
            if storm:
                raw += 0.20 * power
                mult *= 1.05 + 0.006 * mastery
            if targets == 1:
                mult *= 2.0
            if has(TALENT_RAGING_STORM):
                mult *= 1.12
            mult *= (1.0 + 0.40 * wind) * 0.5
            for t in range(targets):
                hit("Windstorm", _PHYS if storm else _PLAIN, raw * mult, 1.0, now, t, strikes * (1.0 - gust))
                if gust > 0.0:
                    dealt = hit("Windstorm (атаки)", _ATTACK, (raw + 0.20 * power) * mult, stats["attack_potency"], now, t,
                                strikes * gust)
                    on_attack(now, t, share(strikes * gust), dealt, False)
                if wind > 0.0:  # faerie fire on DamageEventTarget: the target of the hit before
                    shred[(t - 1 + targets) % targets].maybe(now, SHRED_DUR, share(strikes * wind), share(strikes * wind))

        def illusion(count: float) -> None:
            nonlocal ghost_new
            if illusions:
                ghost_new += count * share(0.50 * luck)

        def item_effects(now: float) -> None:
            """Item effects of an attack (IsDamageAttack)."""
            recover(now)
            gain_mana(attack_mana_gain(stats))
            if stats["fire_orb"]:
                for t in range(targets):
                    hit("Всплеск огня", _PLAIN, 20.0 + 0.35 * stats["agi"], 1.0, now, t, 1.0)
            if sulfuras is not None:
                if sulfuras.attack():
                    for t in range(targets):
                        hit("Sulfuras", _MAGIC, stats["agi"], 1.0, now, t, 1.0)
                hit("Sulfuras (удар)", _ENH, dcs(), 0.0, now, 0, sulfuras_echo_chance(stats["luck"]))

        def attack(now: float) -> None:
            nonlocal shift_two, shift_one
            raw = dcs()
            if now < shift_until:
                raw += 0.40 * agi * (shift_two + shift_one)
            dealt = hit("Автоатака", _ATTACK, raw, stats["attack_potency"], now, 0, stats["auto_pct"])
            on_attack(now, 0, 1.0, dealt, False)
            shift_one, shift_two = shift_two, 0.0
            item_effects(now)
            procs.on_attack(now, 100.0 * crit_share(now))

        order = ((B_STORM, B_CLOUD, B_WALK, B_TORNADO, B_SKY, B_RUSH) if storm_first
                 else (B_CLOUD, B_WALK, B_TORNADO, B_SKY, B_RUSH, B_STORM))
        flush_at = GRID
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
            attack_at = max(next_attack, free_at, storm_until)
            cast_at = far
            choice = -1
            for b in order:
                if ((b == B_WALK and not combat) or (b == B_STORM and combat) or (b == B_CLOUD and not use_cloud)):
                    continue
                ready = max(nxt[b], free_at)
                if b == B_SKY or b == B_RUSH or (b == B_CLOUD and illusions):  # not in the form O01K
                    ready = max(ready, storm_until)
                if b == B_SKY and armed > 0.5:
                    ready = max(ready, armed_until)
                if b == B_STORM:
                    if storm_until > ready:  # again just before the form ends
                        ready = max(ready, storm_until - 0.30)
                    elif hold and armed > 0.5 and armed_until > ready:  # after the attack that uses Skyslash
                        ready = max(ready, min(armed_until, attack_at + 0.001))
                if ready < cast_at - 1e-9:
                    cast_at, choice = ready, b
            bolt_at = far
            bolt = None
            for d in tornados:
                if d[0] < bolt_at:
                    bolt_at, bolt = d[0], d
            tick = tick_at if tick_at <= storm_until + 1e-9 else far
            moment = min(attack_at, cast_at, bolt_at, tick, rush_at, flush_at)
            if moment >= FIGHT:
                break
            clock = moment
            if moment == tick:
                tick_at = moment + tick_gap
                windstorm_tick(moment)
                continue
            if moment == rush_at:
                rush_at = far
                raw = 75.0 * RANK + 1.20 * dcs()
                if storm:
                    raw *= 1.05 + 0.006 * mastery
                if wears(ITEM_WINDWALKER):
                    raw *= 1.25
                rush_until = moment + (6.0 if has(TALENT_WINDFLOW) else 4.0)  # A02L / A0BF B04J
                for t in range(targets):
                    hit("Lightning Rush", _PHYS, raw, 1.0, moment, t, 1.0)
                    if has(TALENT_CHILLING_WINDS):
                        chill[t].maybe(moment, CHILLING_CHILL, 0.0, 1.0)  # a chilled enemy freezes instead
                continue
            if moment == flush_at:
                weight, ghosts = cyc_mass, ghost_old
                cyc_mass, ghost_old, ghost_new = 0.0, ghost_new, 0.0
                if weight > 1e-12:
                    cyclone_land(moment, weight)
                if ghosts > 1e-12:  # the attack of the Illusion on a random enemy
                    for t in range(targets):
                        hit("Illusions", _PHYS, 25.0 + (dcs() + 0.50 * agi), 1.0, moment, t, ghosts / targets)
                flush_at = moment + GRID
                continue
            if bolt is not None and moment == bolt_at:
                t = bolt[2] % targets  # a random enemy
                bolt[0] = moment + (0.50 if has(TALENT_GREATER_TORNADO) else 0.75)
                bolt[2] += 1
                if bolt[0] >= bolt[1] - 1e-9:
                    tornados.remove(bolt)
                stacks = min(TORNADO_MAX_STACKS, stacks + 1)
                hit("Tornado", _PHYS, 25.0 * RANK + (0.30 * agi + 0.10 * dcs()) + (0.20 * dcs() if storm else 0.0), 1.0,
                    moment, t, 1.0)
                if wears(ITEM_SKYWRATH) and nxt[B_SKY] > moment:
                    nxt[B_SKY] = max(moment, nxt[B_SKY] - 0.30 * share(0.50 * luck))
                continue
            if choice >= 0 and cast_at <= attack_at:
                if not pay(COST[choice], moment):
                    nxt[choice] = moment + 0.25
                    continue
                if run == 0:
                    actions.append((moment, NAMES[choice]))
                instant = choice in (B_SKY, B_CLOUD)  # Absk, AOwk
                hit_at = moment if instant else moment + CAST_POINT
                busy = (moment if instant else moment + cast_time) + stats["cast_stun_lock"]
                if sulfuras is not None:
                    sulfuras.cast()
                haste = stats["haste"] + (0.10 if has(TALENT_WINDFLOW) and moment < rush_until else 0.0)
                flat = 0.0
                if choice == B_TORNADO and has(TALENT_GREATER_TORNADO):
                    flat = 2.0
                if choice == B_RUSH and has(TALENT_EYE_OF_THE_STORM):
                    flat = 1.5
                nxt[choice] = moment + _cooldown(BASE_CD[choice], haste, stats, flat)
                in_form = moment < storm_until
                if has(TALENT_WIND_SHIFT) and choice != B_CLOUD:
                    shift_until, shift_two, shift_one = hit_at + SHIFT_DUR, 1.0, 0.0
                if choice == B_STORM:
                    if upheaval:
                        quantile, alive = QUANTILES[resets % len(QUANTILES)][run], 1.0
                    if not in_form:
                        rate = 1.0
                        if has(TALENT_PIERCING_GUST):
                            rate += 0.25 * attack_speed(moment)
                        if upheaval:
                            rate += 0.10 + 0.006 * mastery
                        if storm:
                            rate += haste
                        if wears(ITEM_WARBEADS):
                            rate += 0.20
                        tick_gap = WINDSTORM_PERIOD / rate
                        tick_at = hit_at + tick_gap
                    storm_until = hit_at + (WINDSTORM_DUR / (1.0 + haste) if storm else WINDSTORM_DUR)
                elif choice == B_WALK:
                    walk_until = hit_at + WALK_DUR
                elif choice == B_TORNADO:
                    fury = 1.0
                    tornados.append([hit_at, hit_at + (7.0 + 0.20 * potency), 0])
                elif choice == B_SKY:
                    armed, armed_until = 1.0, hit_at + SKY_BUFF
                elif choice == B_RUSH:
                    rush_at = hit_at + RUSH_DELAY
                    busy = max(busy, rush_at)
                    if storm:
                        cyclone(hit_at, 1.0)
                    illusion(1.0)
                if not in_form:  # Illusions: O00Y only
                    illusion(1.0)
                next_attack = max(next_attack, busy)
                continue
            attack(moment)
            next_attack = moment + SWING * (1.20 if stats["galactic"] else 1.0) / (1.0 + attack_speed(moment))
        recover(FIGHT)

    if runs > 1:
        for name in list(sources):
            sources[name] = sources[name] / runs
    total = sum(sources.values())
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
