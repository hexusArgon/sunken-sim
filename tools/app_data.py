"""Write app/static/data.json: classes, the items each class can wear, talents, glyphs and the map's tooltips.

    python tools/app_data.py

Tooltips keep the map's colour codes (|cAARRGGBB ... |r); the pages draw them. Run it again when the map or a class's
talent list changes.
"""
from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from farm.protocol import HERO_LABEL, HERO_NAME, SPECS  # noqa: E402
from farm.runner import source_map  # noqa: E402
from farm.top import GLYPH_INCLUDE, SEALS, TALENT_EXCLUDE  # noqa: E402
from sunken_sim import library as L  # noqa: E402
from sunken_sim.search import GLYPHS, _item_kind, pools_for  # noqa: E402
from sunken_sim.shadow import MIND_AMPLIFIER, TALENT_SLOT_ITEMS  # noqa: E402

OUT = ROOT / "app" / "static" / "data.json"
PAGES = ROOT / "docs" / "sim-html" / "sources"
COLOR = {"paladin": "#F48CBA", "priest": "#FFFFFF", "shaman": "#2F8FFF", "mage": "#3FC7EB", "druid": "#FF7C0A",
         "berserker": "#C41E3A", "hunter": "#AAD372", "death_knight": "#9B2335", "demon_hunter": "#A330C9",
         "dragon_sentinel": "#33937F", "feral_druid": "#D4A017", "monk": "#00FF98", "necromancer": "#8FA9C9",
         "rogue": "#FFF468", "siren": "#5FD3C6", "tidewarrior": "#4F7CD8", "tinker": "#C9A36A", "warlock": "#8788EE",
         "warrior": "#C69B6D", "windmaster": "#A8E0F0", "witch_doctor": "#B5559B"}
ORDER = ("paladin", "priest", "shaman", "mage", "druid", "berserker", "hunter", "death_knight", "demon_hunter",
         "dragon_sentinel", "feral_druid", "monk", "necromancer", "rogue", "siren", "tidewarrior", "tinker", "warlock",
         "warrior", "windmaster", "witch_doctor")


def raw(value: str, strings: dict[int, str]) -> str:
    m = re.fullmatch(r"TRIGSTR_(\d+)", value or "")
    text = strings.get(int(m.group(1)), "") if m else value or ""
    return re.sub(r"\|n", "\n", text, flags=re.I).replace("\r\n", "\n").replace("\r", "\n").strip()


def ability_tips(strings) -> dict[str, str]:
    """Ability name -> learn tooltip, else the first level's, with colours."""
    import class_page_tips as T

    keep = L._resolve
    L._resolve = raw
    try:
        by_code: dict = {}
        T._ability_tips(strings, by_code)
    finally:
        L._resolve = keep
    out: dict[str, str] = {}
    for name, learn, level1 in by_code.values():
        plain = re.sub(r"\|c[0-9a-fA-F]{8}|\|r", "", name).strip()
        if plain and (learn or level1):
            out.setdefault(plain, learn or level1)
    return out


def name_tips(hero: str) -> dict:
    path = PAGES / f"{hero}.tsx"
    m = re.search(r"^const NAME_TIPS: [^=]*=\s*(.*?);\s*$", path.read_text(encoding="utf-8"), re.M) if path.exists() else None
    return json.loads(m.group(1)) if m else {}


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
        names = importlib.import_module(f"farm.hybrid.{hero}_cl").TALENT_NAMES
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
    data = {
        "heroes": [{"id": h, "name": HERO_NAME[h], "label": HERO_LABEL[h], "color": COLOR[h],
                    "specs": [{"id": s, "name": s.replace("_", " ").title()} for s in SPECS[h]]} for h in ORDER],
        "items": items, "heroItems": hero_items, "talents": talents,
        "glyphs": {c: {"name": n, "tip": tip(c)} for c, n in sorted(glyphs.items(), key=lambda x: x[1])},
        "nameTips": {h: name_tips(h) for h in ORDER}, "abilityTips": ability_tips(strings),
    }
    assert sorted(ORDER) == sorted(SPECS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    blank = [v["name"] for v in items.values() if not v["tip"]]
    print(OUT, OUT.stat().st_size, "items", len(items), "abilities", len(data["abilityTips"]), "no tooltip:", blank[:10])


if __name__ == "__main__":
    main()
