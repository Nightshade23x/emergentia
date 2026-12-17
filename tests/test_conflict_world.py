import unittest
from random import Random

from emergentia.conflict import ConflictWorld, ConflictAction, endpoint
from emergentia.cooperation import GiftAction
from emergentia.economy import MarketAction
from emergentia.memory import MemoryWorld, endpoint as memory_endpoint
from emergentia.model import Action, Resource, WorldConfig


def adjacent(w):
    p, q = next((p, (p[0]+1, p[1])) for p, t in w.tiles.items()
                if t.resource == Resource.FOOD and t.quantity >= 2
                and w.is_walkable((p[0]+1, p[1])))
    w.agents[0].position, w.agents[1].position = p, q


def world(mode='conflict', population=2):
    w = ConflictWorld(WorldConfig(seed=5, population=population),
                      layout='dispersed', mode=mode, bonus=0.)
    adjacent(w)
    return w


class ConflictWorldTests(unittest.TestCase):
    def test_theft_and_guard_conserve_stock(self):
        w = world()
        w.step({0: Action.GATHER})
        w.step({1: ConflictAction.STEAL_FOOD_WEST, 0: ConflictAction.GUARD})
        self.assertEqual(w.agents[0].inventory[Resource.FOOD], 1)
        self.assertEqual(w.agents[1].inventory[Resource.FOOD], 0)
        self.assertEqual(w.conflict_events[-1]['status'], 'guarded')
        w.step({1: ConflictAction.STEAL_FOOD_WEST})
        self.assertEqual(w.agents[0].inventory[Resource.FOOD], 0)
        self.assertEqual(w.agents[1].inventory[Resource.FOOD], 1)
        r = endpoint(w)
        self.assertEqual((r['successful_thefts'], r['guarded_attempts'], r['guard_actions']), (1, 1, 1))
        self.assertEqual(w.hostile_attempts[1, 0], 2)
        self.assertEqual(w.hostile_successes[1, 0], 1)

    def test_pending_sale_invalidated_by_theft(self):
        w = world()
        w.step({0: Action.GATHER})
        w.step({0: MarketAction.SELL_FOOD_2})
        self.assertIn(0, w.pending)
        w.step({1: ConflictAction.STEAL_FOOD_WEST})
        self.assertNotIn(0, w.pending)
        self.assertEqual(endpoint(w)['successful_thefts'], 1)

    def test_gift_priority_and_prior_event_snapshot(self):
        w = world()
        w.step({0: Action.GATHER})
        w.step({0: GiftAction.GIVE_FOOD_EAST, 1: ConflictAction.STEAL_FOOD_WEST})
        self.assertEqual(w.conflict_events[-1]['status'], 'stock_unavailable')
        self.assertEqual(w.agents[1].inventory[Resource.FOOD], 1)
        self.assertEqual(w.conflict_events[-1]['prior_gifts_received'], 0)
        self.assertEqual(endpoint(w)['gifts'], 1)
        w.step({0: ConflictAction.STRIKE_EAST, 1: ConflictAction.STRIKE_WEST})
        self.assertEqual([e['prior_received'] for e in w.conflict_events[-2:]], [1, 0])
        self.assertEqual(w.conflict_events[-2]['damage'], 5)
        self.assertEqual(endpoint(w)['mutual_hostile_pairs'], 1)

    def test_invalid_choice_does_not_mutate(self):
        w = world()
        before = w.metrics()
        with self.assertRaises(ValueError):
            w.step({1: ConflictAction.STEAL_FOOD_WEST})
        self.assertEqual(w.tick, 0)
        self.assertEqual(w.metrics(), before)
        self.assertEqual(w.conflict_events, [])
        w.conflict_mode = 'control'
        with self.assertRaises(ValueError):
            w.step({0: ConflictAction.GUARD})
        self.assertEqual(w.tick, 0)

    def test_control_reproduces_legacy_world(self):
        cfg = WorldConfig(seed=5, population=2)
        w = world('control')
        v = MemoryWorld(cfg, layout='dispersed', bonus=0.)
        adjacent(v)
        sequence = [{0: Action.GATHER}, {0: GiftAction.GIVE_FOOD_EAST},
                    {1: GiftAction.GIVE_FOOD_WEST}, {0: Action.EAT}] + [{}]*20
        for actions in sequence:
            self.assertEqual(w.step(actions), v.step(actions))
        r = endpoint(w)
        self.assertTrue(all(r[k] == value for k, value in memory_endpoint(v).items()))
        self.assertEqual(r['hostile_attempts']+r['guard_actions']+r['hostile_action_opportunities'], 0)

    def test_random_hostile_choices_accounting(self):
        w = world(population=4)
        rng = Random(23)
        for _ in range(150):
            if not w.agents:
                break
            actions = {}
            for i in w.agents:
                choices = [Action.WAIT, Action.GATHER, Action.EAT, *w.gift_targets(i),
                           *w.hostile_targets(i)]
                if w.can_guard(i):
                    choices.append(ConflictAction.GUARD)
                actions[i] = rng.choice(choices)
            w.step(actions)
            endpoint(w)


if __name__ == '__main__':
    unittest.main()
