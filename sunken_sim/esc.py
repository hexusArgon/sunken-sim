"""ESC skill points from Sunken City Stats Menu (war3map.j Trig_Stats_Dialog).

Per-point values and cap 20 are from the live map dialog / button actions.
Allocation after gear search: greedy — for each of SKILL_POINTS steps, try +1
on every attr still under ESC_CAP and keep the best DPS.
"""

from __future__ import annotations

import os
from typing import Callable

# Map: udg_ESC_Points_Cap = 20
ESC_CAP = 20

# The run's own hero (tools/run_opencl.py --level, --esc-points, --esc): read by the kernels' build options, the point search
# and the polishing stage. Nothing set = level 15 with 30 points over every stat.
def hero_level() -> int:
    value = int(os.environ.get("FARM_LEVEL") or 15)
    if not 1 <= value <= 15:
        raise ValueError(f"FARM_LEVEL {value}: 1..15")
    return value


def pool_targets() -> int:
    """Targets of the run: its top-N items, talents and gains come from the one-slot table of that number (farm/top.py)."""
    value = int(os.environ.get("FARM_TARGETS") or 5)
    if not 1 <= value <= 10:
        raise ValueError(f"FARM_TARGETS {value}: 1..10")
    return value


def esc_total() -> int:
    """Points to spend: 2 per hero level unless the run says otherwise."""
    raw = os.environ.get("FARM_ESC_POINTS")
    return int(raw) if raw not in (None, "") else 2 * hero_level()


def esc_open() -> tuple[str, ...]:
    """The stats the run may put points into."""
    names = [x for x in os.environ.get("FARM_ESC", "").split(",") if x]
    if set(names) - set(ESC_ATTRS):
        raise ValueError(f"FARM_ESC: unknown {sorted(set(names) - set(ESC_ATTRS))}")
    return tuple(a for a in ESC_ATTRS if a in names) if names else ESC_ATTRS


def slots_at(level: int) -> tuple[int, int]:
    """Talents and glyphs a hero of the level holds (trigger Level_Ups: talents at 4 and 6, glyphs at 3 and 6; Forbidden Seal's
    max(min(level / 2, 3), 1)). An item with a talent slot adds one talent."""
    return max(min(level // 2, 3), 1), 1 if level < 3 else 2 if level < 6 else 3


# Order matches Stats Menu buttons (Armor trigger exists but is not in the dialog).
ESC_ATTRS: tuple[str, ...] = (
    "health",  # +30 HP via tech R004
    "mana",  # +20 mana via tech R000
    "healing_power",  # +1 HealingPower_Items (+1% tip)
    "haste",  # +1% haste / CDR (0.01)
    "attack_speed",  # +2% (0.02 AttackSpeed_Items)
    "damage",  # +2 Attack Damage via tech R002
    "crit",  # +1% CriticalStrike_ChanceFlat
    "potency",  # +0.5 Potency_Stat
    "mastery",  # +1 Mastery_Stat
    "luck",  # +0.01 Luck_Items → Luck_Multiplier = 1 + luck
    "pet_damage",  # +1.5 PetDamage_Items (+1.5%)
)

# Build field name for each ESC attr
BUILD_FIELD = {
    "health": "health_points",
    "mana": "mana_points",
    "healing_power": "healing_power_points",
    "haste": "haste_points",
    "attack_speed": "attack_speed_points",
    "damage": "damage_points",
    "crit": "crit_points",
    "potency": "potency_points",
    "mastery": "mastery_points",
    "luck": "luck_points",
    "pet_damage": "pet_damage_points",
}


def empty_points() -> dict[str, int]:
    return {name: 0 for name in ESC_ATTRS}


def points_from_build(build) -> dict[str, int]:
    return {name: int(getattr(build, BUILD_FIELD[name], 0) or 0) for name in ESC_ATTRS}


def apply_points(build, points: dict[str, int]):
    """Return a copy of build with ESC point fields set from points."""
    kwargs = {
        "talents": build.talents,
        "glyphs": build.glyphs,
        "items": build.items,
        "potency_points": int(points.get("potency", 0)),
        "mastery_points": int(points.get("mastery", 0)),
        "crit_points": int(points.get("crit", 0)),
        "luck_points": int(points.get("luck", 0)),
        "haste_points": int(points.get("haste", 0)),
        "attack_speed_points": int(points.get("attack_speed", 0)),
        "damage_points": int(points.get("damage", 0)),
        "health_points": int(points.get("health", 0)),
        "mana_points": int(points.get("mana", 0)),
        "healing_power_points": int(points.get("healing_power", 0)),
        "pet_damage_points": int(points.get("pet_damage", 0)),
    }
    return type(build)(**kwargs)


def points_payload(points: dict[str, int]) -> dict[str, int]:
    """JSON-friendly full ESC split."""
    return {name: int(points.get(name, 0)) for name in ESC_ATTRS}


def greedy_points(
    score_fn: Callable[[dict[str, int]], float],
    total: int | None = None,
    cap: int = ESC_CAP,
    attrs: tuple[str, ...] = ESC_ATTRS,
) -> tuple[float, dict[str, int]]:
    """Spend `total` points one-by-one; each step pick the under-cap attr with best DPS.

    Ties keep the earlier attr in `attrs` order. If every trial is no better than
    the current score, still spend on the first under-cap attr (points are not left
    on the table).
    """
    from sunken_sim.shadow import SKILL_POINTS

    if total is None:
        total = SKILL_POINTS
    counts = empty_points()
    best_dps = float(score_fn(counts))
    for _ in range(total):
        pick: str | None = None
        pick_dps = -1.0
        for name in attrs:
            if counts[name] >= cap:
                continue
            trial = dict(counts)
            trial[name] += 1
            dps = float(score_fn(trial))
            if dps > pick_dps:
                pick_dps = dps
                pick = name
        if pick is None:
            break
        counts[pick] += 1
        best_dps = pick_dps
    return best_dps, counts
