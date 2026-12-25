"""Which talents and glyphs add any damage, alone or together with one other thing.

    python3.11 tools/pair_gains.py all        (after tools/one_slot_gpu.py all)

For every spec each talent and glyph is measured on the bare hero; those that add nothing are measured again with every
item, talent and glyph as a single partner. -> extract/pair-gains.json {hero: {spec: {code: [gain, partner]}}}: the gain in
percent of the DPS without it, partner "" when it pays alone; a code that never pays has [0, ""]. All against five targets;
what adds nothing there is tried again against one and against ten, and its row then ends with that number.
The app's default choice of talents and glyphs comes from here (tools/app_data.py).
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
OUT = ROOT / "extract" / "pair-gains.json"
TARGETS = (5, 1, 10)
LEAST = 1e-9  # relative: below it is float noise


def measure(hero: str) -> dict:
    from farm import runner as R
    from farm.hybrid import class_cl as C
    from farm.hybrid.polish import talents_of
    from farm.top import GLYPH_INCLUDE
    from one_slot_gpu import HEROES
    from sunken_sim.esc import ESC_ATTRS
    from sunken_sim.search import GLYPHS

    cfg = HEROES[hero]
    mod = importlib.import_module(cfg["module"])
    space, items = C.full_space(hero, cfg["class_name"], mod.TALENT_NAMES)
    sources, zero, out = R.source_map(items), [0] * len(ESC_ATTRS), {}
    for _title, spec in cfg["specs"]:
        box = {}

        def run(cases):
            engine = box["engine"]
            dps, _g, status = engine.pick([engine.picks_of(i) for i, _t, _gl in cases], [engine.talent_mask(t) for _i, t, _gl in cases],
                                          [engine.glyph_mask(g) for _i, _t, g in cases], [zero] * len(cases))
            if status.any():
                raise SystemExit(f"{hero} {spec}: kernel declined {int((status != 0).sum())} rows")
            return [float(d) for d in dps]

        talents = talents_of(hero, mod)
        glyphs = sorted({**GLYPHS, **GLYPH_INCLUDE.get((hero, spec), {})})
        one = [((p.code,), (), ()) for p in space.pieces] + [((), (t,), ()) for t in talents] + [((), (), (g,)) for g in glyphs]
        row = {code: [0, ""] for code in (*talents, *glyphs)}
        for targets in TARGETS:
            box["engine"] = getattr(mod, cfg["engine"])(space, items, sources, targets, None, spec)
            mark = [] if targets == TARGETS[0] else [targets]
            base, *alone = run([((), (), ())] + one)
            single, cases = dict(zip(one, alone)), []
            for me in [((), (t,), ()) for t in talents] + [((), (), (g,)) for g in glyphs]:
                code = (me[1] + me[2])[0]
                if row[code][0]:
                    continue
                if single[me] > base * (1 + LEAST):
                    row[code] = [round((single[me] / base - 1) * 100, 4), "", *mark]
                else:
                    cases += [(me, other) for other in one if other != me]
            both = run([tuple(a + b for a, b in zip(me, other)) for me, other in cases]) if cases else []
            for (me, other), dps in zip(cases, both):
                code, gain = (me[1] + me[2])[0], (dps / single[other] - 1) * 100
                if gain > LEAST * 100 and gain > row[code][0]:
                    row[code] = [round(gain, 4), sum(other, ())[0], *mark]
        out[spec] = row
        names = {**mod.TALENT_NAMES, **GLYPHS, "I0OH": "Beastfury", **{c: i.name for c, i in items.items()}}
        print(hero, spec, "with a partner:", {names[c]: f"{g}% {names[p]}" for c, (g, p, *_t) in row.items() if p},
              "not at five targets:", [names[c] for c, r in row.items() if len(r) > 2], "never:", [names[c] for c, r in row.items() if not r[0]], flush=True)
    return out


def main() -> None:
    from one_slot_gpu import HEROES

    data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for hero in HEROES if sys.argv[1] == "all" else sys.argv[1:]:
        data[hero] = measure(hero)
        OUT.write_text(json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
