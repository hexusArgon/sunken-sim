"""The settings of one run: what the form sends, checked against the map's catalog."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from farm.catalog import own_preset
from farm.protocol import HERO_NAME, SPECS
from farm.top import top_talents

STATIC = Path(__file__).resolve().parent / "static"
POOLS = ("mixed", "shop", "drop")
LIMITS = {"top": (10, 250), "targets": (1, 8), "workers": (1, 8), "shown": (1, 20), "budget": (0, 10080)}
LEAST_TALENTS, LEAST_GLYPHS = 3, 3
DEFAULTS = {"top": 150, "targets": 5, "workers": 4, "shown": 20, "budget": 0, "boss": False, "moving": False,
            "pool": "mixed", "polish": True, "add": [], "force": [], "ban": [], "on": [], "off": [], "title": ""}


class Bad(ValueError):
    """A setting the run cannot start with; the text is shown in the form."""


@lru_cache(maxsize=1)
def data() -> dict:
    return json.loads((STATIC / "data.json").read_text(encoding="utf-8"))


def _whole(raw, name: str, title: str) -> int:
    lo, hi = LIMITS[name]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw != int(raw) or not lo <= raw <= hi:
        raise Bad(f"{title}: a whole number from {lo} to {hi} is needed")
    return int(raw)


def _codes(raw, title: str) -> list[str]:
    if not isinstance(raw, list) or not all(isinstance(c, str) for c in raw):
        raise Bad(f"{title}: a list is needed")
    return list(dict.fromkeys(raw))


def check(raw: dict) -> dict:
    """One run's settings, complete and valid, or Bad."""
    if not isinstance(raw, dict):
        raise Bad("no settings")
    got = {**DEFAULTS, **{k: v for k, v in raw.items() if k in DEFAULTS or k in ("hero", "spec")}}
    hero, spec = got.get("hero"), got.get("spec")
    if hero not in SPECS or spec not in SPECS[hero]:
        raise Bad("choose a class and a specialization")
    who = f"{HERO_NAME[hero]} {spec.replace('_', ' ').title()}"
    out = {"hero": hero, "spec": spec,
           "top": _whole(got["top"], "top", "Items in the scan"), "targets": _whole(got["targets"], "targets", "Targets"),
           "workers": _whole(got["workers"], "workers", "Processes"), "shown": _whole(got["shown"], "shown", "Places in the report"),
           "budget": _whole(got["budget"], "budget", "Time limit"), "title": str(got["title"] or "").strip()[:80]}
    for key in ("boss", "moving", "polish"):
        if not isinstance(got[key], bool):
            raise Bad(f"{key}: yes or no")
        out[key] = got[key]
    if got["pool"] not in POOLS:
        raise Bad("no such item pool")
    out["pool"] = got["pool"]
    d = data()
    items, wearable = d["items"], set(d["heroItems"][hero])
    add, force, ban, on, off = (_codes(got[k], t) for k, t in (("add", "Add"), ("force", "Always worn"), ("ban", "Ban"),
                                                               ("on", "Talents and glyphs"), ("off", "Talents and glyphs")))
    for code in add + force:
        if code not in wearable:
            raise Bad(f"{who} cannot wear {items[code]['name'] if code in items else code}")
    add = [c for c in add if c not in force]
    small = d["pays"][hero][spec]  # the spec's talents and glyphs
    off += [c for c in ban if c in small and c not in off]  # settings of 24 December 2026 kept them among the banned
    ban = [c for c in ban if c in items]
    on, off = ([c for c in x if c in small] for x in (on, off))  # one choice serves several classes: the others' talents do not matter here
    on = [c for c in on if c not in off]
    both = [items[c]["name"] for c in ban if c in add or c in force]
    if both:
        raise Bad("both added and banned: " + ", ".join(both))
    if len(force) > 5:
        raise Bad("at most five items can be always worn: one slot must stay free for the scan")
    kinds = [items[c]["kind"] for c in force]
    if kinds.count("leg") > 1 or kinds.count("orb") > 1:
        raise Bad("two legendaries or two orbs are always worn: the map allows one")
    if "stack" in kinds:
        raise Bad(f"{items[force[kinds.index('stack')]]['name']} can be worn several times, so it cannot be always worn, only added")
    out.update(add=add, force=force, ban=ban, on=on, off=off)
    talents, glyphs = chosen(out)
    if len(talents) < LEAST_TALENTS:
        raise Bad(f"{who}: choose at least three talents")
    if len(glyphs) < LEAST_GLYPHS:
        raise Bad(f"{who}: choose at least three glyphs")
    return out


def chosen(s: dict) -> tuple[list[str], list[str]]:
    """The talents and glyphs of the run: those that pay (alone or with a partner, extract/pair-gains.json), changed by hand."""
    d = data()
    pays = d["pays"][s["hero"]][s["spec"]]
    use = [c for c, (gain, *_how) in pays.items() if c not in s["off"] and (gain > 0 or c in s["on"])]
    return [c for c in use if c in d["talents"][s["hero"]]], [c for c in use if c in d["glyphs"]]


def preset(s: dict) -> str:
    """The scan tries the chosen talents that pay alone (and those switched on by hand), the polishing stage all chosen ones."""
    talents, glyphs = chosen(s)
    scan = set(top_talents(s["hero"], s["spec"])) & set(talents)
    late = [c for c in talents if c not in scan]
    if s["polish"] and len(scan) >= 4:
        late = [c for c in late if c in s["on"]]
    out = [c for c in data()["pays"][s["hero"]][s["spec"]] if c not in talents and c not in glyphs]
    return own_preset([*s["add"], *late], s["force"], [*s["ban"], *out])


def scenario(s: dict) -> str:
    return ",".join(name for name, on in (("boss", s["boss"]), ("moving", s["moving"])) if on)
