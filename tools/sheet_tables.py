"""The tabs of the Google Sheet "Sunken City 1 слот, 5 целей" from extract/*one-slot*.json (tools/one_slot_gpu.py all).

    python tools/sheet_tables.py out.json          every tab: items, talents, glyphs as rows of cells
    python tools/sheet_tables.py out.json out.xlsx  and one wide sheet with all blocks side by side, to copy from

A tab holds three tables: items at column A, talents to the right of them (first row), glyphs below the talents after one
empty row. Items start with the bare hero; talents and glyphs end with it. All are sorted by the first spec's DPS.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXTRACT = ROOT / "extract"
SHEET = "1Cnn9KJfwdI9pKEZMR_6T-xKCO674TsqYP5Bb4bsCj6w"
BARE = {"items": "Без предмета", "talents": "Без таланта", "glyphs": "Без глифа"}
CODED_GLYPHS = ("Druid", "Feral Druid", "Shaman")  # their glyph tables have a code column


def plain(text: str) -> str:
    cleaned = re.sub(r"\|c[0-9a-fA-F]{8}|\|r", "", text or "", flags=re.I)
    return re.sub(r"\|n", "\n", cleaned, flags=re.I).replace("\r\n", "\n").replace("\r", "\n").strip()


def tabs() -> dict:
    from farm.protocol import HERO_NAME
    from sunken_sim.library import load_items

    tips = {i.rawcode: plain(i.tip) for i in load_items()}
    names_of = {i.rawcode: i.name for i in load_items()}  # some talents carry a working name in the kernels
    classes = json.loads((EXTRACT / "one-slot-classes.json").read_text(encoding="utf-8"))
    out = {}
    for hero, tab in sorted(HERO_NAME.items(), key=lambda x: x[1]):
        if tab in classes:
            d = classes[tab]
            specs, bare = d["specs"], d["bare"]
            items = [(r["name"], r["code"], r["source"], r["dps"]) for r in d["items"]]
            small = {k: [(r["name"], "", plain(r["tip"]), r["dps"]) for r in d[k]] for k in ("talents", "glyphs")}
        else:
            name = "feral-druid" if hero == "feral_druid" else hero
            d = json.loads((EXTRACT / f"{name}-one-slot.json").read_text(encoding="utf-8"))
            specs = [h[:-4] for h in d["items"][0] if h.endswith(" DPS")]
            n = len(specs)
            bare = d["items"][1][3:3 + n]
            items = []
            for r in d["items"][2:]:
                bound = [b for b in r[3 + n:3 + 2 * n] if b]  # the button a Diamond Ring was bound to
                label = r[0] if not bound else f"{r[0]} ({bound[0] if len(set(bound)) == 1 else ' / '.join(bound)})"
                items.append((label, r[1], r[2], r[3:3 + n]))
            small = {k: [(names_of.get(r[1], r[0]) if k == "talents" else r[0], r[1], tips.get(r[1], ""), r[2:2 + n]) for r in d[k][2:]] for k in ("talents", "glyphs")}
        head = [f"{s} DPS" for s in specs]
        items.sort(key=lambda r: (-r[3][0], r[0]))
        block = {"specs": specs, "talent_col": 5 + len(specs) if tab in ("Druid", "Tidewarrior") else 8, "items":
                 [["Предмет", "Описание", "Код", "Источник", *head], [BARE["items"], "", "", "", *bare]]
                 + [[name, tips.get(code, ""), code, source, *dps] for name, code, source, dps in items]}
        for key, title in (("talents", "Талант"), ("glyphs", "Глиф")):
            coded = key == "glyphs" and tab in CODED_GLYPHS
            rows = sorted(small[key], key=lambda r: (-r[3][0], r[0]))
            names = [r[0] for r in rows]
            block[key] = [[title, "Описание", *(["Код"] if coded else []), *head]] + [
                [f"{name} ({code})" if code and names.count(name) > 1 else name, tip, *([code] if coded else []), *dps]
                for name, code, tip, dps in rows] + [[BARE[key], "", *([""] if coded else []), *bare]]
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
