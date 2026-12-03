from emergentia.economy_b import PersistentWorld, CurriculumTrainer, simulate
from emergentia.economy import EconomyConfig, MarketAction, MarketBenchmark
from emergentia.model import WorldConfig, Resource, Action
import torch

def world(ttl=3,reserve=0,trade=True): return PersistentWorld(WorldConfig(population=4),EconomyConfig(trade_enabled=trade),ttl,reserve)

def test_delayed_match():
    w=world(); w.agents[1].inventory[Resource.FOOD]=1
    w.step({0:MarketAction.BUY_FOOD_4}); w.step({1:MarketAction.SELL_FOOD_2})
    assert len(w.ledger)==1 and w.coins[0]==97 and w.coins[1]==103 and not w.pending
    assert w.order_events['matched']==2

def test_expiry():
    w=world(ttl=2); w.agents[1].inventory[Resource.FOOD]=1
    w.step({0:MarketAction.BUY_FOOD_4}); w.step({}); w.step({1:MarketAction.SELL_FOOD_2})
    assert not w.ledger and w.order_events['expired']==1

def test_replace_and_no_self_trade():
    w=world(reserve=1); w.step({0:MarketAction.BUY_FOOD_4}); w.step({0:MarketAction.SELL_FOOD_1})
    assert not w.ledger and w.order_events['replaced']==1 and len(w.pending)==1

def test_consumed_stock_invalidates_order():
    w=world(reserve=1); w.step({0:MarketAction.SELL_FOOD_2}); w.step({0:Action.EAT}); w.step({1:MarketAction.BUY_FOOD_4})
    assert not w.ledger and w.order_events['invalidated']==1

def test_dead_order_cancelled():
    w=world(); w.warmth[0]=0; w.agents[0].health=1; w.step({0:MarketAction.BUY_FOOD_4})
    assert 0 not in w.pending and w.order_events['death_cancelled']==1

def test_disabled():
    w=world(reserve=1,trade=False); w.step({0:MarketAction.BUY_FOOD_4,1:MarketAction.SELL_FOOD_1}); assert not w.ledger and not w.pending

def test_conservation_reserves():
    w=world(reserve=4); start={r:sum(t.quantity for t in w.tiles.values() if t.resource==r)+sum(a.inventory[r] for a in w.agents.values()) for r in Resource}; p=MarketBenchmark(1)
    for _ in range(250):
        if not w.agents: break
        w.step(p.choose_actions(w))
    m=w.metrics(); assert m['money_supply']==400
    for r,regen,used in [(Resource.FOOD,w.total_regrown_food,w.total_consumed_food),(Resource.WOOD,w.total_regrown_wood,w.total_wood_burned),(Resource.STONE,0,0)]:
        assert start[r]+regen==m['world_resources'][r.value]+m['agent_inventory'][r.value]+w.lost_inventory[r]+used
    assert w.valid_orders==sum(w.order_events[k] for k in ('matched','expired','replaced','invalidated','death_cancelled'))+len(w.pending)

def test_curriculum_and_update():
    torch.set_num_threads(1)
    for stage,spec,reserve in [('warmup',False,2),('bridge',True,4),('target',True,0)]:
        t=CurriculumTrainer(1,8,4,None,stage,12,.02,3e-4)
        assert t.world.economy.specialised==spec and t.world.agents[0].inventory[Resource.FOOD]==reserve
        assert all(torch.isfinite(torch.tensor(t.update(t.collect(8)))))
