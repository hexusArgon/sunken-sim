"""Item DPS of one sextuple, then talents, glyphs and skill points if it wins."""

from __future__ import annotations

import itertools

from sunken_sim.esc import ESC_ATTRS
from sunken_sim.shadow import TALENT_SLOT_ITEMS, SKILL_POINTS, Build


def item_dps(hero: str, spec: str, targets: int, items: tuple) -> float:
    bare = Build(frozenset(), frozenset(), items, 0, 0, 0, 0)
    return _fight(hero, spec, targets, bare)


def greedy_floor(hero: str, spec: str, targets: int, pieces: list, items: dict) -> float:
    """Same gate as run_hp: six greedy slots, no talents and no glyphs."""
    chosen: list = []
    best = 0.0
    for _slot in range(6):
        best_piece = None
        best_dps = -1.0
        for piece in pieces:
            if not _can_take(chosen, piece):
                continue
            trial = tuple(chosen + [items[piece.code]])
            dps = item_dps(hero, spec, targets, trial)
            if dps > best_dps:
                best_dps = dps
                best_piece = piece
        if best_piece is None:
            break
        chosen.append(items[best_piece.code])
        best = best_dps
    return best


def finish_sextuple(
    hero: str,
    spec: str,
    targets: int,
    equipped: tuple,
    talent_codes: list[str],
    glyph_codes: list[str],
    picks_without: int,
    picks_with: int,
    glyph_picks: int,
) -> tuple[float, tuple[str, ...], tuple[str, ...], dict[str, int], int]:
    """Best talents, then glyphs, then greedy ESC points. One fight each for talent/glyph."""
    picks = picks_with if any(item.rawcode in TALENT_SLOT_ITEMS for item in equipped) else picks_without
    fights = 0
    best_talents: tuple[str, ...] = ()
    best_dps = -1.0
    for combo in itertools.combinations(talent_codes, picks):
        dps = _fight(hero, spec, targets, Build(frozenset(combo), frozenset(), equipped, 0, 0, 0, 0))
        fights += 1
        if dps > best_dps:
            best_dps = dps
            best_talents = combo
    best_glyphs: tuple[str, ...] = ()
    for combo in itertools.combinations(glyph_codes, glyph_picks):
        dps = _fight(hero, spec, targets, Build(frozenset(best_talents), frozenset(combo), equipped, 0, 0, 0, 0))
        fights += 1
        if dps > best_dps:
            best_dps = dps
            best_glyphs = combo
    pointed, points, point_fights = score_build(
        hero,
        spec,
        targets,
        Build(frozenset(best_talents), frozenset(best_glyphs), equipped, 0, 0, 0, 0),
    )
    return pointed, best_talents, best_glyphs, points, fights + point_fights


def _can_take(chosen: list, piece) -> bool:
    codes = [item.rawcode for item in chosen]
    if piece.amp or piece.kind in ("leg", "orb", "one"):
        return piece.code not in codes
    return piece.kind == "stack"


def _module(hero: str):
    import importlib

    from farm.protocol import GPU_ONLY

    if hero in GPU_ONLY:
        raise RuntimeError(f"{hero}: the Python fight model was removed; fights run on the OpenCL kernel only")
    return importlib.import_module(f"sunken_sim.{hero}")


def _fight(hero: str, spec: str, targets: int, build: Build) -> float:
    return _module(hero).simulate(build, targets, spec).dps


def score_build(hero: str, spec: str, targets: int, build: Build) -> tuple[float, dict[str, int], int]:
    return _generic(hero, spec, targets, build)


def _generic(hero: str, spec: str, targets: int, build: Build) -> tuple[float, dict[str, int], int]:
    dps, points = _module(hero).best_points(build, targets, spec)
    spent = sum(int(v) for v in points.values()) if isinstance(points, dict) else sum(points)
    fights = 1 if spent == 0 else SKILL_POINTS * len(ESC_ATTRS)
    return dps, points, fights


