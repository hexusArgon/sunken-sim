"""The tabs of the Google Sheet "Sunken City 1 слот" from extract/one-slot (tools/one_slot_gpu.py all), level 15.

    python tools/sheet_tables.py out.json          every tab: items, talents, glyphs as rows of cells
    python tools/sheet_tables.py out.json out.xlsx  and one wide sheet with all blocks side by side, to copy from

A tab holds three tables: items at column A, talents to the right of them (first row), glyphs below the talents after one
empty row. Every spec has ten DPS columns, 1 to 10 targets. Items start with the bare hero; talents and glyphs end with it.
All are sorted by the first spec's DPS against five targets.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SHEET = "1Cnn9KJfwdI9pKEZMR_6T-xKCO674TsqYP5Bb4bsCj6w"
BARE = {"items": "Без предмета", "talents": "Без таланта", "glyphs": "Без глифа"}
CODED_GLYPHS = ("Druid", "Feral Druid", "Shaman")  # their glyph tables have a code column
FIRST = 4  # the column the rows are sorted by: the first spec, five targets


def plain(text: str) -> str:
    cleaned = re.sub(r"\|c[0-9a-fA-F]{8}|\|r", "", text or "", flags=re.I)
    return re.sub(r"\|n", "\n", cleaned, flags=re.I).replace("\r\n", "\n").replace("\r", "\n").strip()


def targets_word(n: int) -> str:
    return f"{n} {'цель' if n == 1 else 'цели' if n < 5 else 'целей'}"


def tabs() -> dict:
    from farm.protocol import HERO_NAME
    from farm.top import _screen, table
    from sunken_sim.library import load_items

    tips = {i.rawcode: plain(i.tip) for i in load_items()}
    names_of = {i.rawcode: i.name for i in load_items()}  # some talents carry a working name in the kernels
    out = {}
    for hero, tab in sorted(HERO_NAME.items(), key=lambda x: x[1]):
        meta, _dps = _screen(hero)
        by_targets = [table(hero, 15, n) for n in range(1, 11)]
        spec_count = len(meta["specs"])

        def cells(pick) -> list[float]:
            """Ten numbers of the first spec, ten of the second, ..."""
            return [pick(t)[s] for s in range(spec_count) for t in by_targets]

        head = [f"{s}, {targets_word(n)}" for s in meta["titles"] for n in range(1, 11)]
        bare = cells(lambda t: t["bare"])
        rows = {k: [(r["code"], r["name"], r["source"], cells(lambda t, k=k, i=i: t[k][i]["dps"])) for i, r in enumerate(by_targets[0][k])]
                for k in ("items", "talents", "glyphs")}
        items = []
        for code, name, source, dps in rows["items"]:
            bound = [b for b in meta["bound"].get(code, ()) if b]  # the button a Diamond Ring was bound to
            items.append((name if not bound else f"{name} ({bound[0] if len(set(bound)) == 1 else ' / '.join(bound)})", code, source, dps))
        items.sort(key=lambda r: (-r[3][FIRST], r[0]))
        block = {"specs": meta["titles"], "talent_col": (5 if tab in ("Druid", "Tidewarrior") else 8 - spec_count) + len(head), "items":
                 [["Предмет", "Описание", "Код", "Источник", *head], [BARE["items"], "", "", "", *bare]]
                 + [[name, tips.get(code, ""), code, source, *dps] for name, code, source, dps in items]}
        for key, title in (("talents", "Талант"), ("glyphs", "Глиф")):
            small = sorted(((names_of.get(c, n) if key == "talents" else n, c, dps) for c, n, _s, dps in rows[key]), key=lambda r: (-r[2][FIRST], r[0]))
            names, coded = [r[0] for r in small], key == "glyphs" and tab in CODED_GLYPHS
            block[key] = [[title, "Описание", *(["Код"] if coded else []), *head]] + [
                [f"{name} ({code})" if names.count(name) > 1 else name, tips.get(code, ""), *([code] if coded else []), *dps]
                for name, code, dps in small] + [[BARE[key], "", *([""] if coded else []), *bare]]
        block["glyph_row"] = len(block["talents"]) + 1
        out[tab] = block
    return out


def workbook(data: dict, path: str) -> dict:
    """All tabs side by side on one sheet "_import", each laid out as its tab: copy that sheet into the spreadsheet and
    paste every block as values. Returns the blocks: first column, rows, columns."""
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "_import"
    left, blocks = 0, {}
    for tab, d in data.items():
        parts = ((0, 0, d["items"]), (0, d["talent_col"], d["talents"]), (d["glyph_row"], d["talent_col"], d["glyphs"]))
        for top, col, rows in parts:
            for i, cells in enumerate(rows):
                for j, v in enumerate(cells):
                    if v != "":
                        c = ws.cell(top + i + 1, left + col + j + 1)
                        c.value = v
                        if isinstance(v, str):
                            c.data_type = "s"  # "=..." and "+15% ..." stay text
        width = max(col + len(rows[0]) for _top, col, rows in parts)
        blocks[tab] = {"col": left, "rows": len(d["items"]), "cols": width}
        left += width
    wb.save(path)
    return blocks


if __name__ == "__main__":
    data = tabs()
    if len(sys.argv) > 2:
        for tab, block in workbook(data, sys.argv[2]).items():
            data[tab]["block"] = block
    Path(sys.argv[1]).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print({t: [len(d[k]) for k in ("items", "talents", "glyphs")] for t, d in data.items()})
