"""Every Russian name a kernel can put into a report has an English one."""
import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from report_names import NAMES, english, name  # noqa: E402


class NamesTest(unittest.TestCase):
    def test_kernels(self):
        found = set()
        for path in (ROOT / "farm" / "hybrid").glob("*_cl.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            found |= {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                      and re.search("[А-Яа-яЁё]", n.value) and len(n.value) < 80
                      and not n.value.startswith("доводка")}  # a line of the log
        self.assertEqual(sorted(found - set(NAMES)), [])

    def test_report(self):
        out = english({"runs": {"mixed": [{"sources": [["Автоатака", 1.0], ["Swipe", 2.0]], "actions": [["0.10", "Haunt (повтор)"]],
                                         "talents": ["Malefic Grasp"], "talentDps": {"Soul Leech": 1.0}}]}}, "warlock")
        self.assertEqual(out["runs"]["mixed"][0], {"sources": [["Auto attack", 1.0], ["Swipe", 2.0]], "actions": [["0.10", "Haunt (repeat)"]],
                                                   "talents": ["Unstable Affliction"], "talentDps": {"Malefic Grasp": 1.0}})
        with self.assertRaises(ValueError):
            name("Новое")


if __name__ == "__main__":
    unittest.main()
