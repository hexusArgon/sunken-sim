"""Re-sim Mage farm top runs for the app's pages (Fire, Frost, Arcane).

    MAGE_SPEC=frost python tools/mage_html_enrich.py
    MAGE_SPEC=fire MAGE_FARM=<results json> python tools/mage_html_enrich.py 10
    MAGE_SPEC=frost MAGE_TOP=150 python tools/mage_html_enrich.py   # sunken-sim-runs/mage-frost-opencl-top150-gpu

Reads a finished top-80 farm result (level 15, ESC 30 greedy; by default the
GPU run in sunken-sim-runs/fire-opencl-top80-gpu or mage-<spec>-opencl-top80-gpu),
re-sims every displayed run (top = "Shop + drop", top_shop, top_random per
.cursor/rules/sim-canvas.mdc; top_shop_random is not shown; 5 targets, the run's
ESC points) with the report mode of the exact OpenCL kernel (farm/hybrid/mage_cl.py; the Python model was removed
2026-12-04) and writes Report fields
(sources, actions, stats, mana_left, bound_spell) plus in-context talent / glyph
scans to app/old/mage-<spec>-enriched.json.

Modeled on tools/druid_html_enrich.py. Diamond Ring binding: simulate() tries
every button and keeps the best one; that choice is reported as bound_spell.
Talent scan: every combo of the spec's farm talents (3, or 4 with Mind
Amplifier) with the run's items, glyphs and ESC. Talent DPS = best combo that
contains it. Glyph scan: every 3-glyph combo with the run's items/talents/ESC.
The scans use the same kernel (an OpenCL float64 device is required).
"""

from __future__ import annotations

import glob
import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = os.environ.get("MAGE_SPEC", "fire")
TOP = int(os.environ.get("MAGE_TOP", "80"))
RUN_DIR = ROOT.parent / "sunken-sim-runs" / ("fire-opencl-top80-gpu" if (SPEC, TOP) == ("fire", 80) else f"mage-{SPEC}-opencl-top{TOP}-gpu")
os.environ.setdefault("FARM_DATA", str(RUN_DIR))

from farm.catalog import for_result, load  # noqa: E402
from report_names import english  # noqa: E402
from farm.hybrid.mage_cl import FIGHT  # noqa: E402
from sunken_sim.esc import ESC_ATTRS, hero_level, apply_points  # noqa: E402
from sunken_sim.library import load_items  # noqa: E402
from sunken_sim.shadow import TALENT_SLOT_ITEMS, Build  # noqa: E402



def _default_farm() -> Path:
    found = sorted(glob.glob(str(RUN_DIR / "results" / "*.json")))
    if not found:
        raise SystemExit(f"no farm result for mage {SPEC}; set MAGE_FARM")
    return Path(found[-1])


FARM = Path(os.environ["MAGE_FARM"]) if os.environ.get("MAGE_FARM") else _default_farm()
OUT = Path(os.environ["OUT"]) if os.environ.get("OUT") else ROOT / "app" / "old" / f"mage-{SPEC}-enriched.json"
TARGETS = int(os.environ.get("TARGETS", "5"))
POOL = os.environ.get("POOL", "mixed")  # the run's own settings (the app passes them)
PRESET = os.environ.get("PRESET") or None
GROUPS = {"mixed": "top", "shop": "top_shop", "drop": "top_random"}

# the run's pool plus the items and talents its rows took from outside it (the polishing stage)
SPACE, ITEMS = for_result("mage", *load(hero="mage", spec=SPEC, pool=POOL, preset=PRESET, top=TOP), json.loads(FARM.read_text(encoding="utf-8")))
FARM_TALENTS = list(SPACE.talents)
FARM_GLYPHS = list(SPACE.glyphs)
TALENT_NAME = dict(SPACE.talent_names)
GLYPH_NAME = dict(SPACE.glyph_names)
TALENT_CODE = {name: code for code, name in TALENT_NAME.items()}
GLYPH_CODE = {name: code for code, name in GLYPH_NAME.items()}
BY_CODE = {item.rawcode: item for item in load_items()}


_CL = None


def _engine():
    """Exact OpenCL kernel for the talent/glyph scans, or None (Python scans)."""
    global _CL
    if _CL is None:
        _CL = False
        if True:
            try:
                from farm.hybrid.mage_cl import MageCL
                from farm.runner import source_map
                _CL = MageCL(SPACE, ITEMS, source_map(ITEMS), TARGETS, spec=SPEC)
                print("talent/glyph scans on", _CL.name, flush=True)
            except Exception as exc:
                raise SystemExit(f"mage: no Python model, the report needs an OpenCL float64 device ({type(exc).__name__}: {exc})")
    return _CL or None


def scan(entry, items, combos) -> list[float]:
    """DPS of (talents, glyphs, points) builds with the run's items."""
    engine = _engine()
    chunk = entry.get("chunk")
    if engine is not None and chunk is not None and 0 <= int(chunk) < SPACE.total \
            and list(SPACE.decode(int(chunk))[0]) == [it.rawcode for it in items]:
        return engine.scores(int(chunk), combos)
    codes = [it.rawcode for it in items]
    dps, _g, status = engine.pick([engine.picks_of(codes)] * len(combos), [engine.talent_mask(t) for t, _g2, _p in combos],
                                  [engine.glyph_mask(g) for _t, g, _p in combos],
                                  [[int(p.get(a, 0)) for a in ESC_ATTRS] for _t, _g2, p in combos])
    if status.any():
        raise SystemExit(f"mage: kernel declined {int((status != 0).sum())} scan rows")
    return [float(d) for d in dps]


def fresh_sim(items, talents, glyphs, points):
    """The kernel's report: sources, casts, mana left, the sheet, the Diamond Ring binding, the Elemental Orb mode."""
    from types import SimpleNamespace

    rep = _engine().report([it.rawcode for it in items], talents, glyphs, points)
    stats = dict(rep["stats"])
    if SPEC == "fire":
        stats["swing"] = stats["attack_base"]  # mage.simulate: the Fire Mage's own swing keeps the base cooldown
    return SimpleNamespace(**dict(rep, stats=stats))


def build_of(items, talents, glyphs, points) -> Build:
    bare = Build(frozenset(talents), frozenset(glyphs), tuple(items), 0, 0)
    return apply_points(bare, points)


def stats_rows(report, points) -> list[list[str]]:
    s = report.stats
    spec = [
        ("Intelligence", "int", "{:.0f}", 1),
        ("Strength", "str", "{:.0f}", 1),
        ("Agility", "agi", "{:.0f}", 1),
        ("Attack Damage", "ad", "{:.1f}", 1),
        ("Potency", "potency", "{:.1f}", 1),
        ("Mastery", "mastery", "{:.0f}", 1),
        ("Crit chance", "crit", "{:.0f}%", 1),
        ("Crit rating", "rating", "{:.2f}", 1),
        ("Haste", "haste", "{:.1f}%", 100),
        ("Attack Speed", "attack_speed", "{:.1f}%", 100),
        ("Luck", "luck", "{:.0f}%", 100),
        ("Healing Power", "healing_power", "{:.0f}", 1),
        ("Pet Damage", "pet_damage", "{:.1f}%", 100),
    ]
    rows = []
    for label, key, fmt, mul in spec:
        if key in s:
            rows.append([label, fmt.format(s[key] * mul)])
    rows.append(["Health from ESC", f"+{30 * int(points.get('health', 0))}"])
    for label, key, fmt in [
        ("Max mana", "mana_max", "{:.0f}"),
        ("Mana regen", "mana_regen", "{:.2f}/s"),
    ]:
        if key in s:
            rows.append([label, fmt.format(s[key])])
    rows.append(["Mana at the end", f"{report.mana_left:.0f}%"])
    for label, key, fmt in [
        ("Attack interval", "swing", "{:.2f} s"),
        ("Hydra attack interval", "hydra_swing", "{:.2f} s"),
        ("Living Bomb tick", "bomb_period", "{:.2f} s"),
        ("Cooldown multiplier (items)", "cd_temp", "×{:.3f}"),
        ("Flat cooldown reduction", "flat_cdr", "{:.2f} s"),
        ("Armor penetration", "armor_pen", "{:.0f}"),
    ]:
        if key in s and s[key]:
            rows.append([label, fmt.format(s[key])])
    if report.orb_mode:
        rows.append(["Elemental Orb", report.orb_mode])
    if report.bound_spell:
        rows.append(["Diamond Ring bound to", report.bound_spell])
    return rows


def enrich(entry: dict) -> dict:
    items = [BY_CODE[it["code"]] for it in entry["items"]]
    talents = [TALENT_CODE[n] for n in entry["talents"]]
    glyphs = [GLYPH_CODE[n] for n in entry["glyphs"]]
    points = {k: int(entry["points"].get(k, 0)) for k in ESC_ATTRS}
    report = fresh_sim(items, talents, glyphs, points)
    sources = sorted(((name, round(total / FIGHT, 1)) for name, total in report.sources.items() if total > 0), key=lambda r: -r[1])
    actions = []
    if report.orb_mode:
        actions.append(["pre", f"Elemental Orb → {report.orb_mode}"])
    if report.bound_spell:
        actions.append(["pre", f"Diamond Ring → bind {report.bound_spell}"])
    actions += [[f"{t:.2f}", name] for t, name in report.actions]

    picks = SPACE.picks_with if any(it.rawcode in TALENT_SLOT_ITEMS for it in items) else SPACE.picks_without
    talent_dps: dict[str, float] = {}
    combos = list(itertools.combinations(sorted(FARM_TALENTS), picks))
    for combo, dps in zip(combos, scan(entry, items, [(c, glyphs, points) for c in combos])):
        for code in combo:
            name = TALENT_NAME[code]
            talent_dps[name] = max(talent_dps.get(name, -1.0), dps)
    glyph_dps: dict[str, float] = {}
    combos = list(itertools.combinations(sorted(FARM_GLYPHS), SPACE.glyph_picks))
    for combo, dps in zip(combos, scan(entry, items, [(talents, c, points) for c in combos])):
        for code in combo:
            name = GLYPH_NAME[code]
            glyph_dps[name] = max(glyph_dps.get(name, -1.0), dps)

    return {
        "farm_dps": round(entry["dps"], 1),
        "dps": round(report.dps, 1),
        "total": round(report.total),
        "manaLeft": round(report.mana_left, 1),
        "bound_spell": report.bound_spell,
        "orb_mode": report.orb_mode,
        "items": entry["items"],
        "talents": entry["talents"],
        "glyphs": entry["glyphs"],
        "points": points,
        "chunk": entry["chunk"],
        "sources": sources,
        "actions": actions,
        "stats": stats_rows(report, points),
        "talentDps": {k: round(v, 1) for k, v in talent_dps.items()},
        "glyphDps": {k: round(v, 1) for k, v in glyph_dps.items()},
    }


def _rel(path) -> str:
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:  # another drive
        return str(path)


def main() -> None:
    farm = json.loads(FARM.read_text(encoding="utf-8"))
    out = {
        "level": hero_level(),
        "targets": TARGETS,
        "spec": SPEC,
        "farm_file": _rel(FARM).replace("\\", "/"),
        "done": farm["done"],
        "end": farm.get("end"),
        "errors": farm["errors"],
        "stopped": farm["stopped"],
        "spec_talents": [TALENT_NAME[c] for c in sorted(FARM_TALENTS)],
        "fire_talents": [TALENT_NAME[c] for c in sorted(FARM_TALENTS)],
        "glyphs": [GLYPH_NAME[c] for c in sorted(FARM_GLYPHS)],
        "runs": {},
    }
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    for mode, key in GROUPS.items():
        rows = []
        for i, entry in enumerate(farm[key][:limit]):
            t0 = time.time()
            row = enrich(entry)
            rows.append(row)
            print(f"{SPEC} {mode} {i + 1}: farm {row['farm_dps']} resim {row['dps']} mana {row['manaLeft']}% bind {row['bound_spell']} ({time.time() - t0:.1f}s)", flush=True)
        out["runs"][mode] = rows
    OUT.write_text(json.dumps(english(out, "mage"), ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()