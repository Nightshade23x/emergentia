"""These tests run without the neural runtime."""
import unittest

from emergentia.conflict_rules import Intent, resolve
from emergentia.model import Resource

FOOD = Resource.FOOD


class ConflictRulesTests(unittest.TestCase):
    def test_contention_and_gift_priority(self):
        health = {0: 100, 1: 100, 2: 100}
        stock = {(0, FOOD): 2}
        attempts = [Intent(1, 0, FOOD), Intent(2, 0, FOOD)]
        r = resolve(attempts, set(), stock, health, {(0, FOOD): 1}, seed=8, tick=1)
        self.assertEqual(sum(x.units for x in r), 1)
        self.assertEqual({x.status for x in r}, {'stolen', 'stock_unavailable'})
        self.assertEqual(r, resolve(attempts[::-1], set(), stock, health,
                                    {(0, FOOD): 1}, seed=8, tick=1))
        self.assertEqual(stock[0, FOOD], 2)

    def test_guard_blocks_theft_and_strike(self):
        r = resolve([Intent(1, 0, FOOD), Intent(2, 0, None)], {0}, {(0, FOOD): 1},
                    {0: 100, 1: 100, 2: 100}, {}, seed=1, tick=1)
        self.assertTrue(all(x.status == 'guarded' and x.units == x.damage == 0 for x in r))

    def test_strike_floor_and_damage_contention(self):
        r = resolve([Intent(1, 0, None), Intent(2, 0, None), Intent(3, 0, None)],
                    set(), {}, {0: 7, 1: 100, 2: 100, 3: 100}, {}, seed=1, tick=1)
        self.assertEqual(sum(x.damage for x in r), 6)
        self.assertEqual(sum(x.status == 'health_floor' for x in r), 1)

    def test_mutual_theft_uses_only_original_stock(self):
        r = resolve([Intent(0, 1, FOOD), Intent(1, 0, FOOD)], set(),
                    {(0, FOOD): 1, (1, FOOD): 1}, {0: 100, 1: 100}, {}, seed=1, tick=1)
        self.assertEqual(sum(x.units for x in r), 2)
        with self.assertRaises(ValueError):
            resolve([Intent(0, 1, FOOD), Intent(1, 0, FOOD)], set(),
                    {(0, FOOD): 0, (1, FOOD): 1}, {0: 100, 1: 100}, {}, seed=1, tick=1)

    def test_invalid_multiple_actions(self):
        with self.assertRaises(ValueError):
            resolve([Intent(0, 1, None), Intent(0, 1, FOOD)], set(),
                    {(1, FOOD): 1}, {0: 100, 1: 100}, {}, seed=1, tick=1)


if __name__ == '__main__':
    unittest.main()
