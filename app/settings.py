"""The settings of one run: what the form sends, checked against the map's catalog."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from farm.catalog import own_preset
from farm.protocol import HERO_NAME, SPECS

STATIC = Path(__file__).resolve().parent / "static"
POOLS = ("mixed", "shop", "drop")
LIMITS = {"top": (10, 250), "targets": (1, 8), "workers": (1, 8), "shown": (1, 20), "budget": (0, 10080)}
DEFAULTS = {"top": 150, "targets": 5, "workers": 4, "shown": 20, "budget": 0, "boss": False, "moving": False,
            "pool": "mixed", "polish": True, "add": [], "force": [], "ban": [], "title": ""}


class Bad(ValueError):
    """A setting the run cannot start with; the text is shown in the form."""


@lru_cache(maxsize=1)
def data() -> dict:
    return json.loads((STATIC / "data.json").read_text(encoding="utf-8"))


def _whole(raw, name: str, title: str) -> int:
    lo, hi = LIMITS[name]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw != int(raw) or not lo <= raw <= hi:
        raise Bad(f"{title}: нужно целое число от {lo} до {hi}")
    return int(raw)


def _codes(raw, title: str) -> list[str]:
    if not isinstance(raw, list) or not all(isinstance(c, str) for c in raw):
        raise Bad(f"{title}: нужен список")
    return list(dict.fromkeys(raw))


def check(raw: dict) -> dict:
    """One run's settings, complete and valid, or Bad."""
    if not isinstance(raw, dict):
        raise Bad("нет настроек")
    got = {**DEFAULTS, **{k: v for k, v in raw.items() if k in DEFAULTS or k in ("hero", "spec")}}
    hero, spec = got.get("hero"), got.get("spec")
    if hero not in SPECS or spec not in SPECS[hero]:
        raise Bad("выбери класс и специализацию")
    who = f"{HERO_NAME[hero]} {spec.replace('_', ' ').title()}"
    out = {"hero": hero, "spec": spec,
           "top": _whole(got["top"], "top", "Предметов в переборе"), "targets": _whole(got["targets"], "targets", "Целей"),
           "workers": _whole(got["workers"], "workers", "Процессов"), "shown": _whole(got["shown"], "shown", "Мест в отчёте"),
           "budget": _whole(got["budget"], "budget", "Лимит времени"), "title": str(got["title"] or "").strip()[:80]}
    for key in ("boss", "moving", "polish"):
        if not isinstance(got[key], bool):
            raise Bad(f"{key}: да или нет")
        out[key] = got[key]
    if got["pool"] not in POOLS:
        raise Bad("нет такого пула предметов")
    out["pool"] = got["pool"]
    d = data()
    items, wearable = d["items"], set(d["heroItems"][hero])
    add, force, ban = (_codes(got[k], t) for k, t in (("add", "Добавить"), ("force", "Закрепить"), ("ban", "Запретить")))
    for code in add + force:
        if code not in wearable:
            raise Bad(f"{who}: предмет {items[code]['name'] if code in items else code} этому классу недоступен")
    add = [c for c in add if c not in force]
    known = set(items) | set(d["talents"][hero]) | set(d["glyphs"])
    ban = [c for c in ban if c in known]  # one ban list serves several classes: the others' talents do not matter here
    both = [items[c]["name"] for c in ban if c in add or c in force]
    if both:
        raise Bad("и добавлено, и запрещено: " + ", ".join(both))
    if len(force) > 5:
        raise Bad("закрепить можно не больше пяти предметов: один слот должен остаться для перебора")
    kinds = [items[c]["kind"] for c in force]
    if kinds.count("leg") > 1 or kinds.count("orb") > 1:
        raise Bad("закреплены две легендарки или две сферы: карта разрешает одну")
    if "stack" in kinds:
        raise Bad(f"{items[force[kinds.index('stack')]]['name']}: такую вещь можно надеть несколько раз, закрепить её нельзя, только добавить")
    left = [g for g in d["glyphs"] if g not in ban and g != "I0OH"]  # Beastfury is only in some pools
    if len(left) < 3:
        raise Bad("запрещены почти все глифы: нужно оставить хотя бы три")
    out.update(add=add, force=force, ban=ban)
    return out


def preset(s: dict) -> str:
    return own_preset(s["add"], s["force"], s["ban"])


def scenario(s: dict) -> str:
    return ",".join(name for name, on in (("boss", s["boss"]), ("moving", s["moving"])) if on)
