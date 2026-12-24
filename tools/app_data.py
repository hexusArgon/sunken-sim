"""Write app/static/data.json: classes, the items each class can wear, talents, glyphs and the map's tooltips.

    python tools/app_data.py

Tooltips keep the map's colour codes (|cAARRGGBB ... |r); the pages draw them. Run it again when the map or a class's
talent list changes.
"""
from __future__ import annotations

import importlib
import json
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from farm.protocol import HERO_NAME, SPECS  # noqa: E402
from farm.runner import source_map  # noqa: E402
from report_names import talent_names  # noqa: E402
from farm.top import GLYPH_INCLUDE, SEALS, TALENT_EXCLUDE, table, top_talents  # noqa: E402
from sunken_sim import library as L  # noqa: E402
from sunken_sim.esc import ESC_ATTRS  # noqa: E402
from sunken_sim.search import GLYPHS, _item_kind, pools_for  # noqa: E402
from sunken_sim.shadow import MIND_AMPLIFIER, TALENT_SLOT_ITEMS  # noqa: E402

OUT = ROOT / "app" / "static" / "data.json"
# ESC stats: name and what one point gives (sunken_sim/esc.py)
ESC = {"health": ("Health", "+30 Health"), "mana": ("Mana", "+20 Mana"), "healing_power": ("Healing Power", "+1% Healing Power"),
       "haste": ("Haste", "+1% Haste"), "attack_speed": ("Attack Speed", "+2% Attack Speed"), "damage": ("Damage", "+2 Attack Damage"),
       "crit": ("Critical Strike", "+1% Critical Strike"), "potency": ("Potency", "+0.5 Potency"), "mastery": ("Mastery", "+1 Mastery"),
       "luck": ("Luck", "+1% Luck"), "pet_damage": ("Pet Damage", "+1.5% Pet Damage")}
ORDER = ("paladin", "priest", "shaman", "mage", "druid", "berserker", "hunter", "death_knight", "demon_hunter",
         "dragon_sentinel", "feral_druid", "monk", "necromancer", "rogue", "siren", "tidewarrior", "tinker", "warlock",
         "warrior", "windmaster", "witch_doctor")


def raw(value: str, strings: dict[int, str]) -> str:
    m = re.fullmatch(r"TRIGSTR_(\d+)", value or "")
    text = strings.get(int(m.group(1)), "") if m else value or ""
    return re.sub(r"\|n", "\n", text, flags=re.I).replace("\r\n", "\n").replace("\r", "\n").strip()


def _ability_tips(strings, by_code: dict | None = None, file: str = "war3mapSkin.w3a") -> dict[str, str]:
    """Hero ability name -> learn tooltip (arut, all levels) from war3mapSkin.w3a, raw with colors."""
    blob = L._extract(L.MAP_PATH, file)
    pos = 0

    def i32():
        nonlocal pos
        v = struct.unpack_from("<i", blob, pos)[0]
        pos += 4
        return v

    ver = i32()
    out: dict[str, str] = {}
    for _table in range(2):
        for _ in range(i32()):
            orig = blob[pos:pos + 4].decode("latin1")
            new = blob[pos + 4:pos + 8].decode("latin1")
            code = orig if new == "\0\0\0\0" else new
            pos += 8
            mods: dict[tuple[str, int], object] = {}
            for _set in range(i32() if ver >= 3 else 1):
                if ver >= 3:
                    i32()
                for _m in range(i32()):
                    mid = blob[pos:pos + 4].decode("latin1")
                    pos += 4
                    kind = i32()
                    level = i32()
                    i32()
                    if kind == 0:
                        val = i32()
                    elif kind in (1, 2):
                        val = struct.unpack_from("<f", blob, pos)[0]
                        pos += 4
                    else:
                        end = blob.index(b"\0", pos)
                        val = blob[pos:end].decode("utf-8", "replace")
                        pos = end + 1
                    pos += 4
                    mods[(mid, level)] = val
            name = L._resolve(str(mods.get(("anam", 0), "")), strings)
            tip = mods.get(("arut", 0))
            if name and isinstance(tip, str):
                text = L._resolve(tip, strings).replace("|n", "\n").strip()
                out.setdefault(name, text)
                if by_code is not None:
                    ub = mods.get(("aub1", 1)) or mods.get(("aub1", 0))
                    ub = L._resolve(ub, strings).replace("|n", "\n").strip() if isinstance(ub, str) else ""
                    by_code[code] = (name, text, ub)
    return out


def ability_tips(strings) -> dict[str, str]:
    """Ability name -> learn tooltip, else the first level's, with colours."""
    keep = L._resolve
    L._resolve = raw
    try:
        by_code: dict = {}
        _ability_tips(strings, by_code)
    finally:
        L._resolve = keep
    out: dict[str, str] = {}
    for name, learn, level1 in by_code.values():
        plain = re.sub(r"\|c[0-9a-fA-F]{8}|\|r", "", name).strip()
        if plain and (learn or level1):
            out.setdefault(plain, learn or level1)
    return out


def name_tips(hero: str) -> dict:
    """Sources and buttons whose name in the runs differs from the map's: [title, tooltip], written by hand."""
    return json.loads((ROOT / "app" / "ui" / "name_tips.json").read_text(encoding="utf-8")).get(hero, {})


def gains(hero: str, codes) -> dict[str, list[float]]:
    """DPS gain of each item alone on the bare hero, percent, one number per spec (tools/one_slot_gpu.py)."""
    t = table(hero)
    return {r["code"]: [round((v / b - 1) * 100, 2) for v, b in zip(r["dps"], t["bare"])] for r in t["items"] if r["code"] in codes}


def readable(color: str) -> str:
    """The map's colour, mixed with white just enough to read as text on the app's dark cards (contrast 4.5)."""
    def light(rgb):
        c = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    rgb = [int(color[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    back = light([0x17 / 255, 0x1b / 255, 0x26 / 255])
    for step in range(101):
        mix = [v + (1 - v) * step / 100 for v in rgb]
        if (light(mix) + 0.05) / (back + 0.05) >= 4.5:
            break
    return "#" + "".join(f"{round(v * 255):02x}" for v in mix)


def colours(names) -> tuple[dict, dict]:
    """The map's palette, and the colour of every ability it mentions in its own texts (red, purple for buffs)."""
    seen: dict[str, Counter] = defaultdict(Counter)
    for color, name in re.findall(r"\|c[0-9a-fA-F]{2}([0-9a-fA-F]{6})([^|\n]{2,40})\|r", L.map_wts_text()):
        seen[name.strip()][color.lower()] += 1
    palette = {"epic": "7c2abb", "legendary": "f28302", "ability": "e74d3e", "talent": "9482c9", "glyph": "f1ae6b", "spec": "f6b687",
               "shop": "81f3ce", "physical": "ff8000", "magical": "0099ff", "healing": "00cc33", "gold": "ffcc00", "bonus": "5ddf26"}
    own = {n: seen[n].most_common(1)[0][0] for n in names if n in seen}
    return {k: readable(v) for k, v in palette.items()}, {n: readable(c) for n, c in own.items() if c not in ("e74d3e", "ffcc00")}


def hero_colours(strings) -> dict[str, str]:
    """Class colours: the hero units' names."""
    units = L._parse_objects(L._extract(L.MAP_PATH, "war3mapSkin.w3u"))
    out = {}
    for mods in units.values():
        m = re.fullmatch(r"\|c[0-9a-fA-F]{2}([0-9a-fA-F]{6})([A-Z][A-Za-z ]+)\|r", raw(str(mods.get("unam", [""])[0]), strings))
        if m:
            out.setdefault(m[2], readable(m[1].lower()))
    return {h: out[HERO_NAME[h]] for h in ORDER}


def other_levels() -> dict:
    """gains() at levels 1..14, for the item list of a run at another level."""
    return {level: {h: {r["code"]: [round((v / b - 1) * 100, 1) for v, b in zip(r["dps"], table(h, level)["bare"])]
                        for r in table(h, level)["items"]} for h in ORDER} for level in range(1, 15)}


def pays() -> dict:
    """What every talent and glyph adds, alone or with one partner (tools/pair_gains.py): the app's default choice."""
    data = json.loads((ROOT / "extract" / "pair-gains.json").read_text(encoding="utf-8"))
    for hero, specs in SPECS.items():
        for spec in specs:
            lost = [c for c in top_talents(hero, spec) if not data[hero][spec][c][0]]
            if lost:
                raise SystemExit(f"{hero} {spec}: talents of the scan pool never pay: {lost}")
    return data


def main() -> None:
    strings = L._parse_strings(L.map_wts_text())
    # the same strings with their comment lines ("// Items: ...") between the number and the brace
    for m in re.finditer(r"STRING (\d+)\s*\n(?://[^\n]*\n)?\{\r?\n(.*?)\r?\n\}", L.map_wts_text(), re.S):
        strings.setdefault(int(m.group(1)), m.group(2))
    skin = L._parse_objects(L._extract(L.MAP_PATH, "war3mapSkin.w3t"))

    def tip(code: str) -> str:
        mods = skin.get(code, {})
        return raw(mods["utub"][0], strings) if "utub" in mods else ""

    items, hero_items, talents = {}, {}, {}
    by_code = {item.rawcode: item for item in L.load_items()}
    for hero in ORDER:
        names = talent_names(hero)
        shop, drop, legs = pools_for(list(by_code.values()), HERO_NAME[hero].replace(" ", ""))
        found = {**{i.rawcode: i for i in shop + drop + legs}, **{c: by_code[c] for c in (MIND_AMPLIFIER, *SEALS) if c in by_code}}
        source = source_map(found)
        for code, item in found.items():
            items.setdefault(code, {"name": item.name, "source": source[code], "kind": _item_kind(item),
                                    "amp": code in TALENT_SLOT_ITEMS, "tip": tip(code)})
        hero_items[hero] = sorted(found, key=lambda c: found[c].name)
        skip = {"I0MD", "I0MC"} | set(TALENT_EXCLUDE.get(hero, ()))
        talents[hero] = {c: {"name": n, "tip": tip(c)} for c, n in sorted(names.items(), key=lambda x: x[1]) if c not in skip}
    glyphs = dict(GLYPHS)
    for more in GLYPH_INCLUDE.values():
        glyphs.update(more)
    tips = ability_tips(strings)
    palette, name_colors = colours([*tips, *(t["name"] for x in talents.values() for t in x.values())])
    color = hero_colours(strings)
    data = {
        "heroes": [{"id": h, "name": HERO_NAME[h], "color": color[h],
                    "specs": [{"id": s, "name": s.replace("_", " ").title()} for s in SPECS[h]]} for h in ORDER],
        "items": items, "heroItems": hero_items, "talents": talents,
        "glyphs": {c: {"name": n, "tip": tip(c)} for c, n in sorted(glyphs.items(), key=lambda x: x[1])},
        "gains": {h: gains(h, set(hero_items[h])) for h in ORDER}, "pays": pays(),
        "nameTips": {h: name_tips(h) for h in ORDER}, "abilityTips": tips,
        "palette": palette, "nameColors": name_colors, "esc": [{"id": a, "name": n, "tip": t} for a, (n, t) in ESC.items()],
    }
    assert sorted(ORDER) == sorted(SPECS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    assert tuple(ESC) == ESC_ATTRS
    (OUT.parent / "gains.json").write_text(json.dumps(other_levels(), separators=(",", ":")), encoding="utf-8")
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    blank = [v["name"] for v in items.values() if not v["tip"]]
    print(OUT, OUT.stat().st_size, "items", len(items), "abilities", len(data["abilityTips"]), "no tooltip:", blank[:10])


if __name__ == "__main__":
    main()
