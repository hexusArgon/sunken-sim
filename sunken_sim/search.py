"""Full single-target search.

Every priest talent triple, every glyph triple and greedy ESC (30 points, cap 20)
are simulated. Every item is simulated when the six slots are filled and
again whenever a slot can be replaced. Nothing is ranked by reading tooltip text.
"""

from __future__ import annotations

import re
from pathlib import Path

from sunken_sim.library import ARCPOWER, MAP_PATH, SHOP_FORMS, Item, _extract, _parse_objects, map_script, map_strings
from sunken_sim.stacking import ORBS, UNIQUE_ONCE, allows_copies

TALENTS = {
    "I0KF": "Dark Torment",
    "I0KG": "Smite",
    "I0PS": "Catharsis",
    "I0SB": "Answered Prayers",
    "I0HL": "Psychic Link",
    "I0PU": "Insanity",
    "I0MJ": "Empyreal Blaze",
    "I0KH": "Blinding Light",
    "I0HP": "Cosmic Horrors",
    "I0SA": "Clairvoyance",
    "I0PT": "Dark Evangelism",
    "I0SC": "Touch of the Naaru",
}
# Healing, incoming mitigation, survival, summons and effects that do not
# raise the hero's own damage stay out. See docs/guide.md.
GLYPHS = {
    "I0HC": "Animosity",
    "I0EN": "Arc Striking",
    "I0GZ": "Battle Frenzy",
    "I0H6": "Blood Violence",
    "I0HB": "Class Mastery",
    "I0EJ": "Fortune",
    "I07B": "Fortitude",
    "I0JA": "Glass Cannon",
    "I0H3": "Hellfire",
    "I0OF": "Mindhaste",
    "I0H4": "Renewal",
    "I0EK": "Supremacy",
    "I0H5": "Thunder",
    "I0AV": "Unsealed Power",
}

# Legacy name: greedy ESC does SKILL_POINTS steps × up to 11 attrs (see esc.py).
# Kept so farm fight-count estimates still import something stable.


_ITEMS: tuple[Item, ...] = ()
_TARGETS = 1
_SPEC = "shadow"


def _item_kind(item: Item) -> str:
    if item.rawcode in LEGENDARIES:
        return "leg"
    if item.rawcode in ORBS:
        return "orb"
    if allows_copies(item.rawcode):
        return "stack"
    return "one"


def shop_codes() -> set[str]:
    body = _shop_body(_map_script())
    return set(re.findall(r"set udg_TasItemShop_Item='(....)'", body))


def _map_script() -> str:
    return map_script()


def _shop_body(script: str) -> str:
    funcs = list(re.finditer(r"(?m)^function\s+(\S+)\s+takes[^\n]*\n", script))
    body = ""
    for index, match in enumerate(funcs):
        if match.group(1) in (
            "Trig_ItemshopGUI_Init_Items_1_Actions",
            "Trig_ItemshopGUI_Init_Items_2_Actions",
        ):
            end = funcs[index + 1].start()
            body += script[match.start() : end]
    return body


LEGENDARIES = frozenset({"I052", "I048", "I053", "I04A", "I0HU", "I09E", "I044", "I0BR"})
EPIC_NAME_COLOR = "007c2abb"


_REPEATABLE = (
    "Item_Use",
    "Drops_Actions",
    "Dig_Actions",
    "Boss_Loot",
    "Boss_Deaths",
    "OnSpellcast",
    "PreDamage",
    "Deathrattle",
    "Recipes",
    "Select_Agi",
    "Select_Str",
    "Select_Int",
    "Blink_Item",
    "Arcpower",
    "Explosive_Set",
    "Transfusion",
    "Arcane_Pulse",
    "Trophies",
    "Skull_Split",
    "Final_Service",
    "Treasure_Bag",
    "Item_Effects",
    "Random_Item",
    "Triple_Kill",
    "Blinding_Night",
    "Eye_Sell",
    "Legendary_Sell",
    "Botanic_Bowl_Use",
)


def single_copy_codes() -> set[str]:
    script = _map_script()
    funcs = [(match.start(), match.group(1)) for match in re.finditer(r"(?m)^function\s+(\S+)\s+takes", script)]

    def owner(pos: int) -> str:
        name = ""
        for start, fname in funcs:
            if start <= pos:
                name = fname
            else:
                break
        return name

    drop: set[str] = set()
    for pool in ("Common", "Uncommon", "Rare", "Epic", "Tomes", "Consumables"):
        drop.update(re.findall(rf"set udg_Drops_{pool}\[\d+\]='(.{{4}})'", script))
    sold = set(re.findall(r"set udg_TasItemShop_Item='(....)'", _shop_body(script)))
    sources: dict[str, list[str]] = {}
    pattern = re.compile(
        r"(?:BlzCreateItemWithSkin|CreateItemLoc|CreateItem|UnitAddItemToSlotById|UnitAddItemByIdSwapped|UnitAddItemById)\("
    )
    for match in pattern.finditer(script):
        found = re.search(r"'(.{4})'", script[match.start() : match.start() + 90])
        if not found:
            continue
        sources.setdefault(found.group(1), []).append(owner(match.start()))
    banned = set()
    for code, places in sources.items():
        if code in drop or code in sold or code in LEGENDARIES:
            continue
        if any(any(token in place for token in _REPEATABLE) for place in places):
            continue
        if len(places) == 1:
            banned.add(code)
    return banned


def class_item_codes() -> dict[str, set[str]]:
    script = _map_script()
    found: dict[str, set[str]] = {}
    for class_name, rawcode in re.findall(r"set udg_ClassItems_(\w+)\[\d+\]='(.{4})'", script):
        found.setdefault(class_name, set()).add(rawcode)
    return found


def is_quest_item(item: Item) -> bool:
    return "Quest Reward" in item.tip or "Quest Item" in item.tip


def _ignored_names_in(path: Path) -> set[str]:
    marker = "Эти вещи в пул не входят:"
    names: set[str] = set()
    if not path.exists():
        return names
    for line in path.read_text(encoding="utf-8").splitlines():
        if marker not in line:
            continue
        raw = line.split(marker, 1)[1].strip().rstrip(".")
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        index = 0
        while index < len(parts):
            if parts[index] == "Pridwen" and index + 1 < len(parts) and parts[index + 1].startswith("Guard of Tirion"):
                names.add("Pridwen, Guard of Tirion")
                index += 2
                continue
            names.add(parts[index])
            index += 1
    return names


def ignored_item_names(hero_class: str | None = None) -> set[str]:
    """Names the guides list as out of the pool.

    The general guide applies to every hero. Priest and mage guides add the
    attack weapons those casters skip.
    """
    docs = Path(__file__).resolve().parents[1] / "docs"
    names = _ignored_names_in(docs / "guide.md")
    extra = {"Priest": "priest.md", "Mage": "mage.md"}
    if hero_class in extra:
        names |= _ignored_names_in(docs / extra[hero_class])
    return names


def _guide_ignored(item: Item, names: set[str]) -> bool:
    plain = item.name.removesuffix(" (Recipe)")
    return item.name in names or plain in names


def epic_codes() -> set[str]:
    """Items whose name is the map's epic purple."""
    strings = map_strings()
    skin = _parse_objects(_extract(MAP_PATH, "war3mapSkin.w3t"))
    found = set()
    for code, mods in skin.items():
        if "unam" not in mods:
            continue
        raw_id = str(mods["unam"][0])
        if not raw_id.startswith("TRIGSTR_"):
            continue
        raw = strings.get(int(raw_id.split("_")[1]), "")
        if EPIC_NAME_COLOR in raw.lower():
            found.add(code)
    return found


PRIMARY = {**dict.fromkeys(("Paladin", "Warrior", "DeathKnight", "Tidewarrior", "Tinker", "Monk", "DragonSentinel"), "strength"),
           **dict.fromkeys(("Hunter", "Berserker", "Siren", "Rogue", "FeralDruid", "Windmaster", "DemonHunter"), "agility"),
           **dict.fromkeys(("Priest", "Mage", "Shaman", "Druid", "Necromancer", "Warlock", "WitchDoctor"), "intel")}


def pools_for(catalog: list[Item], hero_class: str = "Priest") -> tuple[list[Item], list[Item], list[Item]]:
    shop, drop, legendaries = split_catalog(catalog)
    foreign = set().union(*(codes for name, codes in class_item_codes().items() if name != hero_class))

    epics = epic_codes()
    ignored = ignored_item_names(hero_class)

    def allowed(item: Item) -> bool:
        return (
            item.rawcode not in foreign
            and item.rawcode not in SHOP_FORMS
            and ARCPOWER.get(item.rawcode) != PRIMARY.get(hero_class)  # its secondary attribute is never the primary one
            and not is_quest_item(item)
            and not _guide_ignored(item, ignored)
            and (item.rawcode in epics or item.rawcode in LEGENDARIES)
        )

    legendaries = [item for item in legendaries if allowed(item)]
    return (
        [item for item in shop if allowed(item)],
        [item for item in drop if allowed(item)],
        legendaries,
    )


def split_catalog(catalog: list[Item]) -> tuple[list[Item], list[Item], list[Item]]:
    sold = shop_codes()
    # Unique items stay in the pool; the search wears one copy.
    banned = single_copy_codes() - UNIQUE_ONCE

    def is_shop(item: Item) -> bool:
        return item.tip.startswith("Shop Item") or item.rawcode in sold

    shop = [item for item in catalog if is_shop(item) and item.rawcode not in LEGENDARIES and item.rawcode not in banned]
    drop = [
        item
        for item in catalog
        if not is_shop(item) and item.rawcode not in LEGENDARIES and item.rawcode not in banned
    ]
    legendaries = [item for item in catalog if item.rawcode in LEGENDARIES]
    return shop, drop, legendaries
