"""The chunk space for one hero, spec and item pool."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
from pathlib import Path

from farm.paths import data_dir
from farm.protocol import grouped
from farm.space import Piece, Space
from sunken_sim.esc import hero_level, pool_targets, slots_at

CACHE_VERSION = 5

_MEMORY: dict[tuple, tuple[Space, dict]] = {}


def own_parts(preset: str | None) -> dict[str, tuple[str, ...]]:
    """The run's own changes of the top-N pool: "add:A+B;force:C;ban:D+E" (any of them, in any order).

    add: more items, talents and glyphs in the pool; force: items every build wears (added when missing); ban: items,
    talents and glyphs that are left out, of the polishing stage too; drop: the same after the top-N was chosen, so nothing
    takes their place (switched off during a run, farm.switch_off). Empty for no preset."""
    parts: dict[str, tuple[str, ...]] = {}
    if not preset:
        return parts
    for piece in preset.split(";"):
        kind, _, codes = piece.strip().partition(":")
        if kind not in ("add", "force", "ban", "drop"):
            raise RuntimeError(f"unknown preset {preset}")
        found = tuple(dict.fromkeys(code for code in codes.split("+") if code))
        if found:
            parts[kind] = tuple(dict.fromkeys(parts.get(kind, ()) + found))
    if set(parts.get("drop", ())) & set(parts.get("force", ())):
        raise RuntimeError("an always-worn item cannot be switched off")
    both = set(parts.get("ban", ())) & (set(parts.get("add", ())) | set(parts.get("force", ())))
    if both:
        raise RuntimeError("both added and banned: " + ", ".join(sorted(both)))
    return parts


def own_preset(add=(), force=(), ban=(), drop=()) -> str:
    return ";".join(f"{kind}:{'+'.join(codes)}" for kind, codes in (("add", add), ("force", force), ("ban", ban), ("drop", drop)) if codes)


def load(hero: str, spec: str, pool: str, preset: str | None = None, top: int | None = None, level: int | None = None,
         targets: int | None = None) -> tuple[Space, dict]:
    top = int(top) if top else None
    level, targets = level or hero_level(), targets or pool_targets()
    key = (hero, spec, pool, preset or "", top or 0, level, targets)
    cached = _MEMORY.get(key)
    if cached is not None:
        return cached
    own = own_parts(preset)
    if own and not top:
        raise RuntimeError("add:, force: and ban: need top")
    if own.get("force"):
        # top-N pool with these items always worn (farm.forced_pair), e.g. "force:I0BR+I04F"
        from farm.forced_pair import ForcedPieces

        forced = own["force"]
        base, items = load(hero, spec, pool, None, top, level, targets)
        extra = tuple(code for code in own.get("add", ()) + forced if code not in items)  # talents too
        if extra or own.get("ban") or own.get("drop"):
            base, items = load(hero, spec, pool, own_preset(extra, (), own.get("ban", ()), own.get("drop", ())), top, level, targets)
        space = ForcedPieces(base.pieces, base.talents, base.glyphs, forced=forced,
                             picks_without=base.picks_without, picks_with=base.picks_with,
                             glyph_picks=base.glyph_picks, talent_names=base.talent_names,
                             glyph_names=base.glyph_names)
        print(f"space {hero} {spec} {pool} {preset}: {grouped(space.total)} chunks", flush=True)
        _MEMORY[key] = (space, items)
        return space, items
    space, items = _from_disk(hero, spec, pool, preset, top, level, targets)
    _MEMORY[key] = (space, items)
    return space, items


def _from_disk(hero: str, spec: str, pool: str, preset: str | None, top: int | None, level: int, targets: int) -> tuple[Space, dict]:
    pieces, talents, glyphs, talent_names, glyph_names, items, picks_with = _parts(hero, spec, pool, preset, top, level, targets)
    pieces = _scan_order(hero, pieces)
    slots, glyph_picks = slots_at(level)
    picks_without = min(slots, len(talents))
    picks_with = min(picks_with, len(talents))
    digest = _digest(pieces, talents, glyphs, f"{picks_without}-{picks_with}-{glyph_picks}", items)
    label = preset or (f"{pool}-top{top}" if top else pool)
    label = re.sub(r"[:+;]", "-", label)  # Windows file names
    if len(label) > 60:
        label = label[:48] + "-" + hashlib.sha256(label.encode()).hexdigest()[:10]
    path = data_dir() / "cache" / f"{hero}-{spec}-{label}-{digest}.pkl"
    if path.exists():
        try:
            with path.open("rb") as handle:
                space, stored = pickle.load(handle)
            if isinstance(space, Space) and space.total >= 0:
                print(f"space {hero} {spec} {pool}: {grouped(space.total)} chunks", flush=True)
                return space, stored
        except Exception:
            pass
    space = Space(
        pieces,
        talents,
        glyphs,
        picks_without=picks_without,
        picks_with=picks_with,
        glyph_picks=glyph_picks,
        talent_names=talent_names,
        glyph_names=glyph_names,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        pickle.dump((space, items), handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    print(f"space {hero} {spec} {pool}: {grouped(space.total)} chunks", flush=True)
    return space, items


def _parts(hero: str, spec: str, pool: str, preset: str | None, top: int | None, level: int, targets: int):
    from sunken_sim.library import load_items

    if not top:
        raise RuntimeError(f"{hero} needs top (10…250)")
    # "add:CODE+CODE": the top-N pool plus these items, "ban:CODE": without these; for one run only
    own = own_parts(preset)
    return _top_parts(hero, spec, pool, int(top), {item.rawcode: item for item in load_items()}, own.get("add", ()), own.get("ban", ()), own.get("drop", ()), level, targets)


def _top_parts(hero: str, spec: str, pool: str, top: int, by_code: dict, extra: tuple = (), ban: tuple = (), drop: tuple = (),
               level: int = 15, targets: int = 5):
    from farm.top import MIND_AMPLIFIER, top_items, top_talents
    from sunken_sim.shadow import TALENT_SLOT_ITEMS
    from sunken_sim.search import GLYPHS, _item_kind

    if MIND_AMPLIFIER not in by_code:
        raise RuntimeError("the map has no Mind Amplifier X-8000")
    codes = top_items(hero, spec, top, pool, known=set(by_code) - set(ban), level=level, targets=targets)
    codes = [code for code in codes if code not in ban]
    from farm.top import GLYPH_INCLUDE, _talent_names

    talent_names = _talent_names(hero)
    glyph_names = dict(GLYPHS)
    glyph_names.update(GLYPH_INCLUDE.get((hero, spec), {}))
    more_talents = [code for code in extra if code in talent_names]
    more = [code for code in extra if code not in talent_names and code not in glyph_names]  # every glyph is in the pool already
    missing = [code for code in more if code not in by_code]
    if missing:
        raise RuntimeError("no such items: " + ", ".join(missing))
    codes += [code for code in more if code not in codes]
    codes = [code for code in codes if code not in drop]
    ban = (*ban, *drop)
    more_talents = [code for code in more_talents if code not in drop]
    talents = sorted(set(more_talents) | {code for code in top_talents(hero, spec, level, targets) if code not in ban})
    if not talents:
        raise RuntimeError(f"{hero} {spec} has no talents to try")
    pieces = []
    items = {}
    for code in sorted(set(codes)):
        item = by_code[code]
        pieces.append(Piece(code, _item_kind(item), amp=code in TALENT_SLOT_ITEMS, name=item.name))
        items[code] = item
    if len(pieces) < 6:
        raise RuntimeError(f"fewer than six items in the top {top}")
    picks_with = slots_at(level)[0] + (1 if any(piece.amp for piece in pieces) else 0)
    glyph_names = {code: name for code, name in glyph_names.items() if code not in ban}
    if len(glyph_names) < 3:
        raise RuntimeError("at least three glyphs are needed")
    return pieces, talents, sorted(glyph_names), talent_names, glyph_names, items, picks_with


def _scan_order(hero: str, pieces: list) -> list:
    """Items that add much work to a fight come first (extract/item-cost.json, tools/item_cost.py).

    The unranking changes the lowest piece indices slowest, so neighbouring sets share these items and differ in the light
    ones. A graphics card runs 32 neighbouring fights in step and does the work of every item any of them wears. The sets
    and every DPS are the same in any order; only their numbers (and the cache digest) are different.
    """
    path = Path(__file__).resolve().parents[1] / "extract" / "item-cost.json"
    cost = json.loads(path.read_text(encoding="utf-8")).get(hero, {}) if path.exists() else {}
    if not cost:
        return pieces
    usual = sorted(cost.values())[len(cost) // 2]
    return sorted(pieces, key=lambda piece: (-cost.get(piece.code, usual), piece.code))


def _digest(pieces, talents, glyphs, picks_with, items) -> str:
    digest = hashlib.sha1()
    digest.update(f"v{CACHE_VERSION}|{picks_with}|".encode())
    for piece in pieces:
        item = items[piece.code]
        digest.update(f"{piece.code}|{piece.kind}|{int(piece.amp)}|{item.tip}\0".encode())
    digest.update(("|".join(talents) + "\0" + "|".join(glyphs)).encode())
    return digest.hexdigest()[:16]


def with_pieces(space, items: dict, codes, talents=(), talent_names: dict | None = None):
    """The space with more items and talents: runs with a polishing stage (farm.hybrid.polish) or added items hold builds
    from outside the top-N pool. Chunk numbers of the old space do not fit the new one."""
    from sunken_sim.library import load_items
    from sunken_sim.search import _item_kind
    from sunken_sim.shadow import TALENT_SLOT_ITEMS

    have = {piece.code for piece in space.pieces}
    more = sorted(set(codes) - have)
    new_talents = sorted(set(talents) - set(space.talents))
    if not more and not new_talents:
        return space, items
    by_code = {item.rawcode: item for item in load_items()}
    items = dict(items, **{code: by_code[code] for code in more})
    pieces = list(space.pieces) + [Piece(code, _item_kind(by_code[code]), amp=code in TALENT_SLOT_ITEMS,
                                         name=by_code[code].name) for code in more]
    pieces.sort(key=lambda piece: piece.code)
    names = dict(talent_names or {}, **space.talent_names)
    picks_with = space.picks_without + 1 if any(piece.amp for piece in pieces) else space.picks_with
    return Space(pieces, sorted(set(space.talents) | set(new_talents)), space.glyphs, picks_without=space.picks_without,
                 picks_with=picks_with, glyph_picks=space.glyph_picks, talent_names=names,
                 glyph_names=space.glyph_names), items


def for_result(hero: str, space, items: dict, data: dict):
    """The space of a result file: the run's pool plus everything its rows wear."""
    import importlib

    names = importlib.import_module(f"farm.hybrid.{hero}_cl").TALENT_NAMES
    rows = [row for key in ("top", "top_shop_random", "top_shop", "top_random") for row in data.get(key) or []]
    code_of = {name: code for code, name in names.items()}
    code_of.update({name: code for code, name in space.talent_names.items()})
    return with_pieces(space, items, {i["code"] for row in rows for i in row["items"]},
                       {code_of.get(t, t) for row in rows for t in row["talents"]}, dict(names))
