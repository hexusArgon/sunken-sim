"""The settings of one run: what the form sends, checked against the map's catalog."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from farm.catalog import own_preset
from farm.protocol import HERO_NAME, SPECS
from farm.top import top_talents
from sunken_sim.esc import ESC_ATTRS, ESC_CAP, slots_at

STATIC = Path(__file__).resolve().parent / "static"
POOLS = ("mixed", "shop", "drop")
LIMITS = {"top": (10, 250), "targets": (1, 10), "workers": (1, 8), "shown": (1, 20), "budget": (0, 10080), "level": (1, 15), "esc_points": (0, 220)}
DEFAULTS = {"top": 150, "targets": 5, "workers": 1, "shown": 20, "budget": 0, "boss": False, "moving": False, "cpu": False,
            "pool": "mixed", "polish": True, "add": [], "force": [], "ban": [], "on": [], "off": [],
            "level": 15, "esc_points": None, "esc": [], "gone": [], "title": ""}  # esc_points None: two per level; esc []: every stat


class Bad(ValueError):
    """A setting the run cannot start with; the text is shown in the form."""


@lru_cache(maxsize=1)
def data() -> dict:
    return json.loads((STATIC / "data.json").read_text(encoding="utf-8"))


def whole(raw, name: str, title: str) -> int:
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
           "top": whole(got["top"], "top", "Items in the scan"), "targets": whole(got["targets"], "targets", "Targets"),
           "workers": whole(got["workers"], "workers", "Processes"), "shown": whole(got["shown"], "shown", "Places in the report"),
           "budget": whole(got["budget"], "budget", "Time limit"), "title": str(got["title"] or "").strip()[:80]}
    for key in ("boss", "moving", "polish", "cpu"):
        if not isinstance(got[key], bool):
            raise Bad(f"{key}: yes or no")
        out[key] = got[key]
    if got["pool"] not in POOLS:
        raise Bad("no such item pool")
    out["pool"] = got["pool"]
    out["level"] = whole(got["level"], "level", "Hero level")
    out["esc_points"] = None if got["esc_points"] is None else whole(got["esc_points"], "esc_points", "ESC points")
    esc = [a for a in ESC_ATTRS if a in _codes(got["esc"], "ESC stats")]
    out["esc"] = [] if len(esc) == len(ESC_ATTRS) else esc
    room = ESC_CAP * len(esc or ESC_ATTRS)
    if esc_points(out) > room:
        raise Bad(f"{esc_points(out)} ESC points do not fit: at most {ESC_CAP} go into one stat, {room} into the chosen ones")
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
    gone = [c for c in _codes(got["gone"], "Switched off") if (c in items or c in small) and c not in ban and c not in off]
    kept = next((c for c in gone if c in force), None)
    if kept:
        raise Bad(f"{items[kept]['name']} is always worn in this run and cannot be switched off")
    out.update(add=add, force=force, ban=ban, on=on, off=off, gone=gone)
    talents, glyphs = chosen(out)
    least = slots_at(out["level"])
    for have, need, what in ((talents, least[0], "talent"), (glyphs, least[1], "glyph")):
        if len(have) < need:
            raise Bad(f"{who}: a level {out['level']} hero holds {need} {what}{'s' if need > 1 else ''}, so at least {need} must stay on")
    if not set(top_talents(hero, spec, out["level"], out["targets"])) & set(talents) and not set(out["on"]) & set(talents):
        raise Bad(f"{who}: none of the chosen talents adds damage on its own, so the scan has nothing to start with")
    return out


def check_all(raw: list) -> list[dict]:
    """The settings of several runs, all or none. A fault says which run it is in: every class has its own lists."""
    out = []
    for one in raw:
        try:
            out.append(check(one))
        except Bad as exc:
            hero, spec = (one.get("hero"), one.get("spec")) if isinstance(one, dict) else (None, None)
            if len(raw) < 2 or hero not in SPECS or str(exc).startswith(HERO_NAME[hero]):
                raise
            raise Bad(f"{HERO_NAME[hero]} {str(spec).replace('_', ' ').title()}: {exc}") from None
    return out


def esc_points(s: dict) -> int:
    return 2 * s["level"] if s["esc_points"] is None else s["esc_points"]


def chosen(s: dict) -> tuple[list[str], list[str]]:
    """The talents and glyphs of the run: those that pay (alone or with a partner, extract/pair-gains.json), changed by hand."""
    d = data()
    pays = d["pays"][s["hero"]][s["spec"]]
    use = [c for c, (gain, *_how) in pays.items() if c not in s["off"] and c not in s["gone"] and (gain > 0 or c in s["on"])]
    return [c for c in use if c in d["talents"][s["hero"]]], [c for c in use if c in d["glyphs"]]


def preset(s: dict) -> str:
    """The scan tries the chosen talents that pay alone (and those switched on by hand), the polishing stage all chosen ones."""
    talents, glyphs = chosen({**s, "gone": []})  # the pool is the one the run began with; "drop" takes the rest out of it
    scan = set(top_talents(s["hero"], s["spec"], s["level"], s["targets"])) & set(talents)
    late = [c for c in talents if c not in scan]
    if s["polish"] and len(scan) >= 4:
        late = [c for c in late if c in s["on"]]
    out = [c for c in data()["pays"][s["hero"]][s["spec"]] if c not in talents and c not in glyphs]
    return own_preset([*s["add"], *late], s["force"], [*s["ban"], *out], s["gone"])


def scenario(s: dict) -> str:
    return ",".join(name for name, on in (("boss", s["boss"]), ("moving", s["moving"])) if on)
