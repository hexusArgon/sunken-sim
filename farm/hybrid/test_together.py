"""farm.hybrid.together: searches side by side get exactly their own answers."""
import unittest

from farm.hybrid.together import ask, run_together


class TogetherTest(unittest.TestCase):
    def test_answers(self) -> None:
        launches = []

        def answer(requests):
            launches.append(len(requests))
            return [[x * x for x in r] for r in requests]

        def job(n):
            total = 0
            for k in range(n):  # searches of different length
                total += sum(ask()([n, k]))
            return n, total

        got = run_together([lambda n=n: job(n) for n in range(100)], answer)
        self.assertEqual(got, [((n, n ** 3 + sum(k * k for k in range(n))), None) for n in range(100)])
        self.assertEqual(launches, list(range(99, 0, -1)))
        self.assertIsNone(ask())
        self.assertEqual(run_together([], answer), [])

    def test_errors(self) -> None:
        def bad():
            raise ValueError("own")

        got = run_together([bad, lambda: ask()(1)], lambda requests: list(requests))
        self.assertEqual((str(got[0][1]), got[1]), ("own", (1, None)))

        def broken(_requests):
            raise RuntimeError("card")

        got = run_together([lambda: ask()(1), lambda: 5], broken)
        self.assertEqual((str(got[0][1]), got[1]), ("card", (5, None)))


if __name__ == "__main__":
    unittest.main()
