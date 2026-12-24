"""English names of the damage sources and buttons in the reports, and the map's names of the talents.

The kernels name some of them in Russian; their files stay as they are (the fixtures keep these names, and a changed
kernel file would void the speeds measured for the time forecast). tools/*_html_enrich.py translate on the way out, and a
name without a translation stops the report (tools/test_report_names.py finds it earlier). A few talents carry a working
name in the kernels ("Starsurge (I0K0)", the Warlock's "Soul Leech"); the pages show the name the map gives the talent.
"""
from __future__ import annotations

import re

NAMES = {
    "Backdraft (демоны)": "Backdraft (demons)",
    "Blazing Shield (отражение)": "Blazing Shield (reflect)",
    "Blood Bomb (взрыв скелета)": "Blood Bomb (skeleton explosion)",
    "Bloodthirst (удар)": "Bloodthirst (hit)",
    "Bloody Scythe (взрыв)": "Bloody Scythe (explosion)",
    "Burnout (крит, Blazing Strikes)": "Burnout (crit, Blazing Strikes)",
    "Burnout (пассив)": "Burnout (passive)",
    "Cleansing Fire (от лечения)": "Cleansing Fire (from healing)",
    "Corpse Explosion (пассив)": "Corpse Explosion (passive)",
    "Cyclone (атаки)": "Cyclone (attacks)",
    "Executor (эхо)": "Executor (echo)",
    "Fortifying Brew (удар)": "Fortifying Brew (hit)",
    "Grim Scythe (пассив)": "Grim Scythe (passive)",
    "Haunt (повтор)": "Haunt (repeat)",
    "I02F (при получении урона)": "I02F (when damaged)",
    "I0K2 (лечение)": "I0K2 (healing)",
    "I0K3 (лечение)": "I0K3 (healing)",
    "I0ML (союзники)": "I0ML (allies)",
    "Power Strike (WW-повтор)": "Power Strike (WW repeat)",
    "Ruby Dragon Form (огненные снаряды)": "Ruby Dragon Form (fire bolts)",
    "Serpent Sting (тики)": "Serpent Sting (ticks)",
    "Shadow Word: Pain (удар при обновлении)": "Shadow Word: Pain (refresh hit)",
    "Starfire (эхо)": "Starfire (echo)",
    "Suicide Goblin (удар)": "Suicide Goblin (hit)",
    "Sulfuras (удар)": "Sulfuras (hit)",
    "Tidal Strike (доп. атака)": "Tidal Strike (extra attack)",
    "Tigereye Brew (контратака)": "Tigereye Brew (counterattack)",
    "Tombstone (аура)": "Tombstone (aura)",
    "Windstorm (атаки)": "Windstorm (attacks)",
    "Автоатака": "Auto attack",
    "Взрыв Living Bomb": "Living Bomb explosion",
    "Всплеск Frostfire": "Frostfire splash",
    "Всплеск огня": "Fire splash",
    "Гоблины": "Goblins",
    "Клив Hydra": "Hydra cleave",
    "Кобры": "Cobras",
    "Мурлоки": "Murlocs",
    "Наноботы": "Nanobots",
    "Одержимая душа": "Possessed soul",
    "Отражение урона": "Damage reflection",
    "Предметы: дополнительные атаки": "Items: extra attacks",
    "Предметы: накопители": "Items: stacking effects",
    "Предметы: по времени и с кнопки": "Items: timed and on use",
    "Предметы: призванные помощники": "Items: summoned helpers",
    "Предметы: проки с атак": "Items: on-attack procs",
    "Предметы: удары без проков": "Items: hits without procs",
    "Предметы: урон с каста": "Items: on-cast damage",
    "Ракеты турелей": "Turret rockets",
    "Скелеты (Raise Dead/Tombstone)": "Skeletons (Raise Dead/Tombstone)",
    "Удар тьмы": "Dark strike"
}


# labels of the reports made before 25 December 2026
LABELS = {
    "Ловкость": "Agility",
    "Сила атаки": "Attack Damage",
    "Сила": "Strength",
    "Интеллект": "Intelligence",
    "Урон автоатаки": "Auto attack damage",
    "Шанс крита": "Crit chance",
    "Рейтинг крита": "Crit rating",
    "Спешка": "Haste",
    "Скорость (Haste)": "Haste",
    "Скорость атаки": "Attack Speed",
    "Удача": "Luck",
    "Магический бонус": "Magic damage bonus",
    "Физический бонус": "Physical damage bonus",
    "Здоровье от ESC": "Health from ESC",
    "Здоровье": "Health",
    "Мана макс.": "Max mana",
    "Реген маны": "Mana regen",
    "Мана в конце": "Mana at the end",
    "Интервал атаки (без Berserk)": "Attack interval (no Berserk)",
    "Интервал атаки (без баффов)": "Attack interval (no buffs)",
    "Интервал атаки Hydra": "Hydra attack interval",
    "Интервал атаки": "Attack interval",
    "Урон питомцев": "Pet damage",
    "Крит питомцев": "Pet crit",
    "Броня": "Armor",
    "Множитель КД (предметы)": "Cooldown multiplier (items)",
    "Плоское снижение КД": "Flat cooldown reduction",
    "Пробитие брони": "Armor penetration",
    "Diamond Ring привязан к": "Diamond Ring bound to",
    "Тик Living Bomb": "Living Bomb tick",
    "Тик Shadow Word: Pain": "Shadow Word: Pain tick",
    "до боя": "pre"
}


def name(text: str) -> str:
    out = NAMES.get(text, text)
    if re.search("[А-Яа-яЁё]", out):
        raise ValueError(f"no English name for {text!r} (tools/report_names.py)")
    return out


def modern(text: str) -> str:
    """The JSON text of a report made while the app was Russian, in English."""
    def swap(m: re.Match) -> str:
        s = m.group(1)
        s = NAMES.get(s) or LABELS.get(s) or s.replace("Diamond Ring → привязка", "Diamond Ring → bind")
        return '"' + re.sub(r"(?<=[0-9])(/| )с$", r"\1s", s) + '"'

    return re.sub(r'"([^"\\]*[А-Яа-яЁё][^"\\]*)"', swap, text) if re.search("[А-Яа-яЁё]", text) else text


def talent_names(hero: str) -> dict[str, str]:
    """Talent code -> its name in the map."""
    import importlib

    from sunken_sim.library import load_items

    by_code = {i.rawcode: i.name for i in load_items()}
    return {c: by_code.get(c, n) for c, n in importlib.import_module(f"farm.hybrid.{hero}_cl").TALENT_NAMES.items()}


def english(report: dict, hero: str) -> dict:
    """The report with its sources, buttons and talents renamed."""
    import importlib

    real = talent_names(hero)
    new = {old: real[c] for c, old in importlib.import_module(f"farm.hybrid.{hero}_cl").TALENT_NAMES.items()}
    for key in ("spec_talents", "fire_talents"):
        if key in report:
            report[key] = [new.get(n, n) for n in report[key]]
    for rows in report["runs"].values():
        for run in rows:
            run["sources"] = [[name(n), v] for n, v in run["sources"]]
            run["actions"] = [[t, name(n)] for t, n in run["actions"]]
            run["talents"] = [new.get(n, n) for n in run["talents"]]
            if run.get("talentDps"):
                run["talentDps"] = {new.get(n, n): v for n, v in run["talentDps"].items()}
    return report
