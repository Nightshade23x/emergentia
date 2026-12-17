import unittest

from emergentia.alliance_analysis import (GiftChoice, components, conditional_null,
                                          empirical_comparison, spatial_network,
                                          support_network)


def gift(tick, i, j, alternatives=None):
    return GiftChoice(tick, i, j, 'food', False, tuple(alternatives or (j,)))


class AllianceAnalysisTests(unittest.TestCase):
    def test_components_and_support_groups(self):
        gifts = [gift(1, 0, 1), gift(2, 1, 2), gift(201, 1, 0), gift(202, 2, 1)]
        stats, _, _, ties, groups, live = support_network(gifts, [], 400, 200, {0, 1, 2})
        self.assertEqual(ties, {(0, 1), (1, 2)})
        self.assertEqual(groups, [(0, 1, 2)])
        self.assertEqual(stats['support_groups'], 1)
        self.assertEqual(stats['return_gifts'], 2)
        self.assertEqual(live, groups)
        self.assertEqual(components({(0, 1), (2, 3)}), [(0, 1), (2, 3)])

    def test_hostility_and_partial_windows_exclude_tie(self):
        gifts = [gift(1, 0, 1), gift(201, 1, 0)]
        stats = support_network(gifts, [{'tick': 220, 'actor': 1, 'target': 0}],
                                400, 200, {0, 1})[0]
        self.assertEqual(stats['reciprocal_gift_pairs'], 1)
        self.assertEqual(stats['persistent_support_ties'], 0)
        stats = support_network(gifts, [], 300, 200, {0, 1})[0]
        self.assertEqual(stats['persistent_support_ties'], 0)
        stats = support_network(gifts, [], 400, 200, {0})[0]
        self.assertEqual(stats['persistent_support_ties'], 1)
        self.assertEqual(stats['live_support_ties'], 0)

    def test_same_tick_is_not_return_gift(self):
        gifts = [gift(1, 0, 1), gift(1, 1, 0)]
        stats = support_network(gifts, [], 200, 200, {0, 1})[0]
        self.assertEqual(stats['reciprocal_gift_pairs'], 1)
        self.assertEqual(stats['return_gifts'], 0)
        self.assertEqual(stats['persistent_support_ties'], 0)

    def test_spatial_association_requires_consecutive_windows(self):
        contacts = {(0, 0, 1): 40, (1, 0, 1): 40,
                    (0, 1, 2): 50, (2, 1, 2): 50}
        stats, _, ties, groups, live, windows = spatial_network(
            contacts, {0: 600, 1: 600, 2: 600}, 600, 200, {0, 1, 2})
        self.assertEqual(ties, {(0, 1)})
        self.assertEqual(groups, [(0, 1)])
        self.assertEqual(stats['association_pairs'], 2)
        self.assertEqual(len(windows), 3)
        self.assertEqual(stats['association_jaccard_comparisons'], 2)
        self.assertEqual(stats['association_jaccard_sum'], .5)
        self.assertEqual(groups, live)

    def test_joint_lifetime_exposure(self):
        stats, *_ = spatial_network({(0, 0, 1): 20}, {0: 200, 1: 20},
                                    200, 200, {0})
        self.assertEqual(stats['association_pairs'], 0)
        with self.assertRaises(RuntimeError):
            spatial_network({(0, 0, 1): 21}, {0: 200, 1: 20}, 200, 200, {0})

    def test_fixed_choice_null_and_reproducibility(self):
        gifts = [gift(1, 0, 1), gift(201, 1, 0)]
        null = list(conditional_null(gifts, [], 400, 200, {0, 1}, 10, 4))
        self.assertTrue(all(d['persistent_support_ties'] == 1 for d in null))
        self.assertEqual(empirical_comparison(1, [1]*10), (1., 1.))
        gifts = [gift(1, 0, 1, (1, 2)), gift(201, 1, 0, (0, 2))]
        a = list(conditional_null(gifts, [], 400, 200, {0, 1, 2}, 199, 4))
        self.assertEqual(a, list(conditional_null(gifts, [], 400, 200, {0, 1, 2}, 199, 4)))
        self.assertEqual({d['persistent_support_ties'] for d in a}, {0, 1})
        expected, tail = empirical_comparison(1, [d['persistent_support_ties'] for d in a])
        self.assertTrue(0 < expected < 1 and 0 < tail < 1)

    def test_invalid_choice_sets(self):
        with self.assertRaises(ValueError):
            gift(1, 0, 1, (2, 3))
        with self.assertRaises(ValueError):
            gift(1, 0, 1, (0, 1))


if __name__ == '__main__':
    unittest.main()
