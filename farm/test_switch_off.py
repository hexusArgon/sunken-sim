"""Numbers of item sets after items are taken out of the space, and the order in which items finish."""
import itertools
import random
import unittest

from farm.forced_pair import ForcedPieces
from farm.space import Piece, Space
from farm.switch_off import blocks, new_rank, rank_of


def pieces(rnd, n):
    kinds = ["one"] * (n - 6) + ["leg", "leg", "orb", "orb", "stack", "stack"]
    rnd.shuffle(kinds)
    amp = set(rnd.sample([i for i in range(n) if kinds[i] == "one"], 2))
    return [Piece(f"c{i:02d}", k, amp=i in amp) for i, k in enumerate(kinds)]


class RankTest(unittest.TestCase):
    def spaces(self):
        rnd = random.Random(3)
        for n in (9, 11, 12):
            for _ in range(3):
                p = pieces(rnd, n)
                yield rnd, p, (), lambda q: Space(q, ["t"], ["g"])
                one = [x.code for x in p if x.kind != "stack"]
                forced = tuple(rnd.sample([c for c in one], 2))
                kinds = {x.code: x.kind for x in p}
                if [kinds[c] for c in forced].count("leg") < 2 and [kinds[c] for c in forced].count("orb") < 2:
                    yield rnd, p, forced, lambda q, f=forced: ForcedPieces(q, ["t"], ["g"], forced=f)

    def test_against_the_full_list(self):
        for rnd, p, forced, make in self.spaces():
            old = make(p)
            sets = [old.decode(i)[0] for i in range(old.total)]
            for i in rnd.sample(range(old.total), min(200, old.total)):
                self.assertEqual(rank_of(old, sets[i]), i)
                self.assertEqual(rank_of(old, tuple(reversed(sets[i]))), i)
            free = [x.code for x in p if x.code not in forced]
            for gone in (rnd.sample(free, 1), rnd.sample(free, 2)):
                new = make([x for x in p if x.code not in gone])
                if new.total == 0:
                    continue
                stays = [not set(s) & set(gone) for s in sets]
                before = [0, *itertools.accumulate(stays)]
                self.assertEqual(before[-1], new.total)
                step = max(1, old.total // 700)
                for r in [*range(0, old.total, step), old.total]:
                    self.assertEqual(new_rank(old, new, r), before[r])
                    if r < old.total and stays[r]:
                        self.assertEqual(new.decode(before[r])[0], sets[r])

    def test_items_finish_one_by_one(self):
        for _rnd, p, forced, make in self.spaces():
            space = make(p)
            order = blocks(space)
            flat = sorted(r for rows in order for r in rows)
            self.assertEqual(flat[0][0], 0)
            self.assertEqual(flat[-1][1], space.total)
            self.assertTrue(all(a[1] == b[0] for a, b in zip(flat, flat[1:])))
            free = [x.code for x in space.pieces if x.code not in forced]
            for i, rows in enumerate(order):
                for lo, hi in rows:
                    for r in {lo, (lo + hi) // 2, hi - 1}:
                        worn = set(space.decode(r)[0]) - set(forced)
                        self.assertEqual(min(free.index(c) for c in worn), i)

    def test_what_is_not_in_the_space(self):
        space = Space([Piece("a", "leg"), Piece("b", "leg"), Piece("c", "stack"), Piece("d", "one")], ["t"], ["g"])
        self.assertIsNone(rank_of(space, ("a", "b", "c", "c", "c", "d")))
        self.assertIsNone(rank_of(space, ("d", "d", "c", "c", "c", "a")))
        self.assertIsNone(rank_of(space, ("a", "c", "c", "c", "c")))
        self.assertIsNone(rank_of(space, ("x", "c", "c", "c", "c", "c")))


if __name__ == "__main__":
    unittest.main()
