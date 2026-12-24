"""Classes, specializations and the text of a run's live status."""

from __future__ import annotations

PRIEST_SPECS = ("shadow", "discipline", "holy")
MAGE_SPECS = ("frost", "arcane", "fire")
PALADIN_SPECS = ("retribution", "protection", "holy")
SHAMAN_SPECS = ("restoration", "enhancement", "elemental")

POOL_LABEL = {
    "mixed": "Shop + drop",
    "shop": "shop only",
    "drop": "drops only",
}
# Classes whose Python fight model was removed: only the exact OpenCL kernel (farm/hybrid/<hero>_cl.py) fights,
# names and constants live there, checks replay farm/hybrid/fixtures/<hero>.json.
GPU_ONLY = frozenset({"berserker", "death_knight", "demon_hunter", "dragon_sentinel", "druid", "feral_druid", "hunter", "monk", "necromancer", "paladin", "priest", "shaman", "warrior", "rogue", "siren", "tidewarrior", "tinker", "warlock", "windmaster", "witch_doctor",
                      "mage"})
# hero key == module name in sunken_sim; order of specs == SPECS of that module.
SPECS = {
    "priest": PRIEST_SPECS,
    "mage": MAGE_SPECS,
    "paladin": PALADIN_SPECS,
    "shaman": SHAMAN_SPECS,
    "berserker": ("headhunter", "poison", "fury"),
    "death_knight": ("frost", "blood", "unholy"),
    "demon_hunter": ("havoc", "vengeance", "devourer"),
    "dragon_sentinel": ("ruby", "obsidian", "emerald"),
    "druid": ("restoration", "balance"),
    "feral_druid": ("primal", "guardian", "savage"),
    "hunter": ("marksmanship", "beast_mastery", "survival"),
    "monk": ("windwalker", "brewmaster", "mistweaver"),
    "necromancer": ("bone", "blood", "essence"),
    "rogue": ("subtlety", "combat"),
    "siren": ("sharpshooter", "watershaper", "seagrace"),
    "tidewarrior": ("myrmidon", "guardian"),
    "tinker": ("engineering", "demolitions", "nanotech"),
    "warlock": ("demonology", "destruction", "affliction"),
    "warrior": ("protection", "arms", "fury"),
    "windmaster": ("upheaval", "storm", "combat"),
    "witch_doctor": ("voodoo", "poison"),
}
HERO_NAME = {
    "priest": "Priest",
    "mage": "Mage",
    "paladin": "Paladin",
    "shaman": "Shaman",
    "berserker": "Berserker",
    "death_knight": "Death Knight",
    "demon_hunter": "Demon Hunter",
    "dragon_sentinel": "Dragon Sentinel",
    "druid": "Druid",
    "feral_druid": "Feral Druid",
    "hunter": "Hunter",
    "monk": "Monk",
    "necromancer": "Necromancer",
    "rogue": "Rogue",
    "siren": "Siren",
    "tidewarrior": "Tidewarrior",
    "tinker": "Tinker",
    "warlock": "Warlock",
    "warrior": "Warrior",
    "windmaster": "Windmaster",
    "witch_doctor": "Witch Doctor",
}


def grouped(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def clock(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    whole = max(0, int(seconds))
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def rate_text(value: float | None) -> str:
    if value is None:
        return "—"
    if value >= 10:
        return str(int(round(value)))
    return f"{value:.1f}"


def status_text(
    *,
    worker: str,
    hero: str,
    spec: str,
    pool: str,
    targets: int,
    start: int,
    end: int,
    done: int,
    left: int,
    best: float | None,
    errors: int = 0,
    final: bool = False,
    stopped: bool = False,
    elapsed: float | None = None,
    remaining: float | None = None,
    rate: float | None = None,
    rate_max: float | None = None,
    rate_min: float | None = None,
    cpu: float | None = None,
    top: int | None = None,
    admission_policy: str | None = None,
) -> str:
    lines = []
    if final and stopped:
        lines.append(f"{worker} stopped")
    elif final:
        lines.append(f"{worker} done")
    lines.append(
        f"{worker} · {HERO_NAME[hero]} · {spec}{top_label(top)} · {POOL_LABEL[pool]} · {targets} targets"
    )
    lines.append(f"chunks {grouped(start)}–{grouped(end)}")
    if final:
        lines.append(f"done {grouped(done)} of {grouped(done + left)}")
    else:
        lines.append(f"counted {grouped(done)} · left {grouped(left)}")
    if best is None:
        lines.append("no best DPS yet")
    else:
        lines.append(f"best DPS {best:.1f}")
    if elapsed is not None or rate is not None or cpu is not None:
        lines.append(f"elapsed {clock(elapsed)} · left {clock(remaining)}")
        lines.append(f"fights/s {rate_text(rate)} · max {rate_text(rate_max)} · min {rate_text(rate_min)}")
        lines.append(f"CPU {rate_text(cpu)}%")
    if admission_policy is not None:
        lines.append('Bare top-10 heuristic; no global optimum guarantee' if admission_policy in ('bare-top10', 'unsafe-bare-top10')
                     else 'Bare top-50 gate, top-20 written; no global optimum guarantee' if admission_policy == 'bare-top50'
                     else 'Legacy admission policy: ' + str(admission_policy) + ' (not a production mode)')
    if errors:
        lines.append(f"errors {grouped(errors)}")
    return "\n".join(lines)


def top_label(top: int | None) -> str:
    return f" · top {int(top)} + Mind Amplifier" if top else ""
