import unittest

from emergentia.alliances import AllianceWorld
from emergentia.conflict import ConflictWorld, ConflictAction, endpoint
from emergentia.cooperation import GiftAction
from emergentia.model import Action, Resource, WorldConfig


def adjacent(w):
    p, q = next((p, (p[0]+1, p[1])) for p, t in w.tiles.items()
                if t.resource == Resource.FOOD and t.quantity >= 2
                and w.is_walkable((p[0]+1, p[1])))
    w.agents[0].position, w.agents[1].position = p, q


class AllianceWorldTests(unittest.TestCase):
    def test_instrumentation_has_no_effect_on_world(self):
        cfg = WorldConfig(seed=5, population=2)
        w = AllianceWorld(cfg, layout='dispersed', bonus=0., window=2)
        v = ConflictWorld(cfg, layout='dispersed', bonus=0.)
        adjacent(w)
        adjacent(v)
        seq = [{0: Action.GATHER}, {0: GiftAction.GIVE_FOOD_EAST},
               {1: GiftAction.GIVE_FOOD_WEST}, {},
               {1: ConflictAction.STEAL_FOOD_WEST, 0: ConflictAction.GUARD}, {}]
        for actions in seq:
            self.assertEqual(w.step(actions), v.step(actions))
        self.assertEqual(w.metrics(), v.metrics())
        r, pairs, groups, windows = w.snapshot(6)
        self.assertEqual(r['gifts'], 2)
        self.assertEqual(r['reciprocal_gift_pairs'], 1)
        self.assertEqual(r['persistent_support_ties'], 0)  # guarded theft still hostile
        self.assertEqual(r['persistent_association_pairs'], 1)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(len(windows), 3)
        self.assertTrue(all(r[k] == val for k, val in endpoint(v).items()))

    def multi_world(self):
        w = AllianceWorld(WorldConfig(seed=5, population=4), layout='dispersed',
                          bonus=0., window=2)
        p = next(p for p, t in w.tiles.items() if t.resource == Resource.FOOD
                 and w.is_walkable((p[0]+1, p[1])) and w.is_walkable((p[0], p[1]+1)))
        positions = [p, (p[0]+1, p[1]), (p[0], p[1]+1)]
        q = next(q for q in w.tiles if w.is_walkable(q)
                 and abs(p[0]-q[0])+abs(p[1]-q[1]) > 2)
        for i, pos in enumerate(positions+[q]):
            w.agents[i].position = pos
        w.step({0: Action.GATHER})
        return w

    def test_alternatives_match_recipient_need(self):
        w = self.multi_world()
        w.step({0: GiftAction.GIVE_FOOD_EAST})
        self.assertEqual(w.gift_choices[-1].alternatives, (1, 2))
        w = self.multi_world()
        w.agents[2].hunger = 65
        w.step({0: GiftAction.GIVE_FOOD_EAST})
        self.assertEqual(w.gift_choices[-1].alternatives, (1,))
        self.assertEqual(w.snapshot(2)[0]['informative_gifts'], 0)

    def test_persistent_support_without_hostility(self):
        w = AllianceWorld(WorldConfig(seed=5, population=2), layout='dispersed',
                          bonus=0., window=2)
        adjacent(w)
        for actions in [{0: Action.GATHER}, {0: GiftAction.GIVE_FOOD_EAST},
                        {1: GiftAction.GIVE_FOOD_WEST}, {}]:
            w.step(actions)
        r, pairs, groups, _ = w.snapshot(4)
        self.assertEqual(r['persistent_support_ties'], 1)
        self.assertEqual(pairs[0]['persistent_support'], 1)
        self.assertEqual(r['live_support_ties'], 1)
        self.assertEqual(r['support_groups'], 0)  # a pair is not a group of three

    def test_mode_switches(self):
        cfg = WorldConfig(seed=5, population=2)
        modes = {'full': ('memory', 'conflict'), 'hostile_blind': ('memory', 'blind'),
                 'all_blind': ('blind', 'blind'), 'peaceful': ('memory', 'control')}
        for mode, expected in modes.items():
            w = AllianceWorld(cfg, mode=mode)
            self.assertEqual((w.memory_mode, w.conflict_mode), expected)


if __name__ == '__main__':
    unittest.main()
