import copy
import random
import unittest

from emergentia.model import Action, Resource, WorldConfig
from emergentia.stability import StressWorld, interval, run_branches, snapshot, stock, summarise


class StabilityTests(unittest.TestCase):
    def make(self):
        return StressWorld(WorldConfig(seed=86000, population=20))

    def test_shock_stock_and_duration(self):
        w = self.make()
        food_before, wood_before = stock(w, Resource.FOOD), stock(w, Resource.WOOD)
        inv = {i: a.inventory.copy() for i,a in w.agents.items()}
        original = w.config, w.economy
        expected = sum(t.quantity * 20 // 100 for t in w.tiles.values() if t.resource == Resource.FOOD)
        w.begin_shock('food',0,20,80)
        self.assertEqual(stock(w,Resource.FOOD), expected)
        self.assertEqual(w.removed[Resource.FOOD],food_before-expected)
        self.assertEqual(stock(w,Resource.WOOD),wood_before)
        self.assertEqual(inv,{i:a.inventory for i,a in w.agents.items()})
        for _ in range(20):
            w.step({})
            w.check_stock()
        self.assertEqual(w.total_regrown_food,0)
        self.assertEqual((w.config,w.economy),original)
        while w.tick<30:
            w.step({})
        self.assertGreater(w.total_regrown_food,0)
        w.check_stock()

    def test_combined_and_control(self):
        w = self.make()
        c = copy.deepcopy(w)
        original = w.config,w.economy
        c.begin_shock('control',0,10,80)
        w.begin_shock('combined',0,10,100)
        self.assertEqual(stock(w,Resource.FOOD)+stock(w,Resource.WOOD),0)
        self.assertFalse(c.shock_exposed)
        for _ in range(10):
            w.step({})
            c.step({})
        self.assertEqual(w.total_regrown_food+w.total_regrown_wood,0)
        self.assertEqual((w.config,w.economy),original)
        self.assertEqual(w.coins,c.coins)
        w.check_stock()
        c.check_stock()

    def test_paired_export_inputs(self):
        w = self.make()
        def choose(world,rng):
            return {i:rng.choice([Action.WAIT,Action.REST,Action.GATHER]) for i in world.agents}
        branches = list(run_branches(w,random.Random(42),choose,[30],['control','food','wood'],
                                     10,5,80,5))
        self.assertEqual(branches[0][1][:3],branches[1][1][:3])
        self.assertEqual(branches[0][1][:3],branches[2][1][:3])
        raw, periods = [], []
        for shock, rows, finals in branches:
            meta = dict(mode='full',shock=shock,seed=86000)
            raw.extend(meta|r for r in finals)
            by_tick = {r['tick']:r for r in rows}
            periods.append(meta|dict(phase='shock')|interval(by_tick[10],by_tick[15]))
        s,p,r = summarise(raw,periods)
        self.assertEqual(len(s),3)
        self.assertEqual(len(p),3)
        self.assertEqual(len(r),3)
        self.assertEqual(next(x for x in p if x['shock']=='control')['survival_gap'],0)

    def test_extinct_no_exposure(self):
        w = self.make()
        # Emulate an extinction before scheduled onset without fabricating a shock.
        w.agents.clear()
        w.begin_shock('wood',10,5,80)
        self.assertFalse(w.shock_exposed)
        self.assertFalse(w.removed[Resource.WOOD])

    def test_zero_exposure_rate(self):
        w = self.make()
        a = snapshot(w,0)
        b = a | dict(tick=10)
        r = interval(a,b)
        self.assertIsNone(r['trades_per_100_agent_ticks'])


if __name__ == '__main__':
    unittest.main()
