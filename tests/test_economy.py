import pytest
from emergentia.economy import *
from emergentia.model import Action, Resource

def world(**kwargs): return EconomyWorld(WorldConfig(population=4,seed=42),EconomyConfig(**kwargs))

def test_match_and_money():
    w=world(); w.agents[1].inventory[Resource.FOOD]=2
    w.step({0:MarketAction.BUY_FOOD_4,1:MarketAction.SELL_FOOD_2})
    assert w.coins[0]==97 and w.coins[1]==103
    assert w.agents[0].inventory[Resource.FOOD]==1 and w.agents[1].inventory[Resource.FOOD]==1
    assert w.ledger[0]==Transaction(1,0,1,'food',3)
    assert w.metrics()['money_supply']==400

@pytest.mark.parametrize('trade,bid,ask,coins,stock',[(True,1,2,100,1),(False,4,1,100,1),(True,4,1,0,1),(True,4,1,100,0)])
def test_rejected_orders(trade,bid,ask,coins,stock):
    w=world(trade_enabled=trade); w.coins[0]=coins; w.agents[1].inventory[Resource.FOOD]=stock
    w.step({0:MarketAction(f'buy_food_{bid}'),1:MarketAction(f'sell_food_{ask}')})
    assert not w.ledger and w.coins[0]==coins and w.agents[1].inventory[Resource.FOOD]==stock

def test_best_price_priority():
    w=world(); w.agents[2].inventory[Resource.WOOD]=1; w.agents[3].inventory[Resource.WOOD]=1
    w.step({0:MarketAction.BUY_WOOD_4,1:MarketAction.BUY_WOOD_1,2:MarketAction.SELL_WOOD_2,3:MarketAction.SELL_WOOD_4})
    assert len(w.ledger)==1 and w.ledger[0].buyer==0 and w.ledger[0].seller==2

def test_gather_capabilities_and_burning():
    w=world(); a=w.agents[0]; r=w.capabilities[0]; other=Resource.WOOD if r==Resource.FOOD else Resource.FOOD
    a.position=next(p for p,t in w.tiles.items() if t.resource==other and p not in {a.position for a in w.agents.values()})
    w.step({0:Action.GATHER}); assert a.inventory[other]==0
    a.inventory[Resource.WOOD]=1; w.warmth[0]=50
    w.step({0:MarketAction.BURN}); assert w.warmth[0]==89 and a.inventory[Resource.WOOD]==0 and w.total_wood_burned==1

def test_cold_death_accounting():
    w=world(); w.warmth[0]=0; w.agents[0].health=1; w.agents[0].inventory[Resource.WOOD]=2
    result=w.step({}); assert 0 in result.deaths and 0 not in w.agents
    assert w.dead_coins==100 and w.lost_inventory[Resource.WOOD]==2 and w.metrics()['money_supply']==400

def test_long_run_conservation_and_determinism():
    worlds=[EconomyWorld(WorldConfig(seed=40100)) for _ in range(2)]
    for w in worlds:
        start={r:sum(t.quantity for t in w.tiles.values() if t.resource==r) for r in Resource}; p=MarketBenchmark(1)
        for _ in range(600): w.step(p.choose_actions(w))
        m=w.metrics(); assert m['money_supply']==2000 and m['trades']>0
        for r,regen,used in [(Resource.FOOD,w.total_regrown_food,w.total_consumed_food),(Resource.WOOD,w.total_regrown_wood,w.total_wood_burned),(Resource.STONE,0,0)]:
            assert start[r]+regen==m['world_resources'][r.value]+m['agent_inventory'][r.value]+w.lost_inventory[r]+used
    assert worlds[0].ledger==worlds[1].ledger and worlds[0].metrics()==worlds[1].metrics()

def test_neural_training_transfer(tmp_path):
    torch=pytest.importorskip('torch'); torch.set_num_threads(1)
    from emergentia.neural import ActorCritic,save_checkpoint
    from emergentia.economy_neural import economy_observations,ECON_DIM,transfer,save_economy,load_economy,FEATURES
    from emergentia.economy_training import EconomyTrainer
    path=tmp_path/'old.pt'; old=ActorCritic(); save_checkpoint(old,path)
    t=EconomyTrainer(agents=4,horizon=8,warm_start=path,trade_enabled=False)
    ids,x=economy_observations(t.world); assert x.shape==(4,ECON_DIM)
    for a in ORDERS: assert (x[:,FEATURES+ECON_ACTIONS.index(a)]==0).all()
    assert torch.equal(t.model.actor.weight[:len(Action)],old.actor.weight)
    before=t.model.actor.weight.detach().clone(); rows=t.collect(16); assert len(rows)==64 and len(t.completed)==2
    assert all(torch.isfinite(torch.tensor(t.update(rows)))) and not torch.equal(before,t.model.actor.weight)
    path=tmp_path/'new.pt'; save_economy(t.model,path); assert torch.equal(t.model(x)[0],load_economy(path)(x)[0])
