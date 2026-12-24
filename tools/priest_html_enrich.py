"""Re-sim Priest farm top runs for the app's pages (Shadow, Discipline, Holy).

    PRIEST_SPEC=discipline python tools/priest_html_enrich.py
    PRIEST_SPEC=shadow PRIEST_FARM=<results json> python tools/priest_html_enrich.py 10
    PRIEST_SPEC=holy PRIEST_TOP=150 python tools/priest_html_enrich.py   # sunken-sim-runs/priest-holy-opencl-top150-gpu

Reads a finished top-80 farm result (level 15, ESC 30 greedy; by default the
GPU run in sunken-sim-runs/priest-<spec>-opencl-top80-gpu), re-sims every
displayed run ("Shop + drop" = top, top_shop, top_random per
.cursor/rules/sim-canvas.mdc; top_shop_random is not shown; 5 targets, the
run's ESC points) with the exact OpenCL Priest kernel's report (the Python model
was removed 2026-12-08) and writes its fields (sources, actions, stats,
mana_left, bound_spell) plus in-context talent / glyph scans to
app/old/priest-<spec>-enriched.json.

Talent scan: every 3-talent combo (4 with Mind Amplifier) of the spec's farm
talents, with the run's items, glyphs and ESC points. Talent DPS = best combo
that contains it. Glyph scan: every 3-glyph combo, with the run's items,
talents and ESC points. Every fight runs on farm/hybrid/priest_cl.py (an
OpenCL float64 device is required).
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

SPEC = os.environ.get("PRIEST_SPEC", "shadow")
TOP = int(os.environ.get("PRIEST_TOP", "80"))
os.environ.setdefault("FARM_DATA", str(ROOT.parent / "sunken-sim-runs" / f"priest-{SPEC}-opencl-top{TOP}-gpu"))

from farm.catalog import for_result, load  # noqa: E402
from report_names import english  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from sunken_sim.esc import ESC_ATTRS, hero_level  # noqa: E402
from sunken_sim.library import load_items  # noqa: E402
from sunken_sim.shadow import FIGHT, TALENT_SLOT_ITEMS  # noqa: E402


def _default_farm() -> Path:
    found = sorted(glob.glob(str(ROOT.parent / "sunken-sim-runs" / f"priest-{SPEC}-opencl-top{TOP}-gpu" / "results" / "*.json")))
    if not found:
        raise SystemExit(f"no farm result for priest {SPEC}; set PRIEST_FARM")
    return Path(found[-1])


FARM = Path(os.environ["PRIEST_FARM"]) if os.environ.get("PRIEST_FARM") else _default_farm()
OUT = Path(os.environ["OUT"]) if os.environ.get("OUT") else ROOT / "app" / "old" / f"priest-{SPEC}-enriched.json"
TARGETS = int(os.environ.get("TARGETS", "5"))
POOL = os.environ.get("POOL", "mixed")  # the run's own settings (the app passes them)
PRESET = os.environ.get("PRESET") or None
GROUPS = {"mixed": "top", "shop": "top_shop", "drop": "top_random"}

# the run's pool plus the items and talents its rows took from outside it (the polishing stage)
SPACE, ITEMS = for_result("priest", *load(hero="priest", spec=SPEC, pool=POOL, preset=PRESET, top=TOP), json.loads(FARM.read_text(encoding="utf-8")))
FARM_TALENTS = list(SPACE.talents)
FARM_GLYPHS = list(SPACE.glyphs)
TALENT_NAME = dict(SPACE.talent_names)
GLYPH_NAME = dict(SPACE.glyph_names)
TALENT_CODE = {name: code for code, name in TALENT_NAME.items()}
GLYPH_CODE = {name: code for code, name in GLYPH_NAME.items()}
BY_CODE = {item.rawcode: item for item in load_items()}

_CL = None


def _engine():
    """The exact OpenCL Priest kernel on the farm's space."""
    global _CL
    if _CL is None:
        from farm.hybrid.priest_cl import PriestCL
        from farm.runner import source_map

        _CL = PriestCL(SPACE, ITEMS, source_map(ITEMS), TARGETS, spec=SPEC)
        print("fights on", _CL.name, flush=True)
    return _CL


def scan(entry, items, combos) -> list[float]:
    """The simulate().dps (mode 0) of (talents, glyphs, points) builds with the run's items."""
    engine = _engine()
    codes = [it.rawcode for it in items]
    pick = engine.picks_of(codes)
    dps, _g, status = engine.pick([pick] * len(combos), [engine.talent_mask(t) for t, _g2, _p in combos],
                                  [engine.glyph_mask(g) for _t, g, _p in combos],
                                  [[int(p.get(a, 0)) for a in ESC_ATTRS] for _t, _g2, p in combos])
    if status.any():
        raise RuntimeError(f"priest kernel declined {int((status != 0).sum())} scan fights")
    return [float(d) for d in dps]


def report_of(items, talents, glyphs, points):
    """The kernel's report in the shape of the removed shadow.simulate Report."""
    r = _engine().report([it.rawcode for it in items], talents, glyphs, points)
    return SimpleNamespace(dps=r["dps"], total=r["total"], sources=r["sources"], actions=r["actions"], stats=r["stats"],
                           mana_left=r["mana_left"], bound_spell=r["bound_spell"], orb_mode=r["orb_mode"])


def stats_rows(report, points) -> list[list[str]]:
    s = report.stats
    rows = [
        ["Intelligence", f"{s['int']:.0f}"],
        ["Strength", f"{s['str']:.0f}"],
        ["Agility", f"{s['agi']:.0f}"],
        ["Attack Damage", f"{s['ad']:.1f}"],
        ["Potency", f"{s['potency']:.1f}"],
        ["Mastery", f"{s['mastery']:.0f}"],
        ["Crit chance", f"{s['crit']:.0f}%"],
        ["Crit rating", f"{s['rating']:.2f}"],
        ["Haste", f"{s['haste'] * 100:.1f}%"],
        ["Attack Speed", f"{s['attack_speed'] * 100:.1f}%"],
        ["Luck", f"{s['luck'] * 100:.0f}%"],
        ["Healing Power", f"{s['healing_power']:.0f}"],
        ["Pet Damage", f"{s['pet_damage'] * 100:.1f}%"],
        ["Health from ESC", f"+{30 * int(points.get('health', 0))}"],
        ["Max mana", f"{s['mana_max']:.0f}"],
        ["Mana regen", f"{s['mana_regen']:.2f}/s"],
        ["Mana at the end", f"{report.mana_left:.0f}%"],
        ["Attack interval", f"{s['swing']:.2f} s"],
    ]
    if SPEC != "holy":  # Holy has no Shadow Word: Pain
        rows.append(["Shadow Word: Pain tick", f"{s['swp_period']:.2f} s"])
    rows += [
        ["Cooldown multiplier (items)", f"×{s['cd_temp']:.3f}"],
        ["Flat cooldown reduction", f"{s['flat_cdr']:.2f} s"],
        ["Armor penetration", f"{s['armor_pen']:.0f}"],
    ]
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
    report = report_of(items, talents, glyphs, points)
    sources = sorted(((name, round(total / FIGHT, 1)) for name, total in report.sources.items()), key=lambda r: -r[1])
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
        "glyphs": [GLYPH_NAME[c] for c in sorted(FARM_GLYPHS)],
        "runs": {},
    }
    if SPEC == "shadow":
        out["shadow_talents"] = out["spec_talents"]
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    for mode, key in GROUPS.items():
        rows = []
        for i, entry in enumerate(farm[key][:limit]):
            t0 = time.time()
            row = enrich(entry)
            rows.append(row)
            print(f"{SPEC} {mode} {i + 1}: farm {row['farm_dps']} resim {row['dps']} mana {row['manaLeft']}% "
                  f"bind {row['bound_spell']} ({time.time() - t0:.1f}s)", flush=True)
        out["runs"][mode] = rows
    OUT.write_text(json.dumps(english(out, "priest"), ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
