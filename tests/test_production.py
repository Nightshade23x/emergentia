import torch
from emergentia.economy import ECON_ACTIONS, GOODS
from emergentia.economy_f import OrderActorCritic
from emergentia.economy_neural import EconomyActorCritic
from emergentia.economy_g import make_world, MechanismPolicy, mechanism_observations
from emergentia.model import Action, Resource, WorldConfig
from emergentia.production import ProductionWorld, production_class, run_horizons


def test_assigned_trajectory_matches_phase5():
    torch.set_num_threads(1)
    net=OrderActorCritic(EconomyActorCritic(),True)
    old=make_world(42,4,'target',12,'dedupe')
    new=ProductionWorld(old.config,'assigned')
    p,q=MechanismPolicy(net,42),MechanismPolicy(net,42)
    for _ in range(160):
        if not old.agents: break
        x,y=p.choose_actions(old),q.choose_actions(new)
        assert x==y
        assert old.step(x)==new.step(y)
        assert old.agents==new.agents and old.pending==new.pending and old.coins==new.coins
    assert old.ledger==new.ledger and old.metrics()==new.metrics()


def test_generalists_can_gather_both_but_not_stone():
    w=ProductionWorld(WorldConfig(seed=45,population=4))
    net=OrderActorCritic(EconomyActorCritic(),True)
    aid=0
    occupied={a.position for a in w.agents.values()}
    for good in Resource:
        w.agents[aid].position=next(p for p,t in w.tiles.items() if p not in occupied and t.resource==good)
        ids,obs=mechanism_observations(w,net)
        mask=obs[ids.index(aid),-len(ECON_ACTIONS)+ECON_ACTIONS.index(Action.GATHER)]
        assert bool(mask)==(good in GOODS)
        w.step({aid:Action.GATHER})
    assert w.harvest[aid,Resource.FOOD]==w.harvest[aid,Resource.WOOD]==1
    assert w.total_gathered[Resource.STONE]==0
    assert all(not r['assigned_role'] for r in w.agent_rows())


def test_gather_and_death_in_same_tick_accounted():
    w=ProductionWorld(WorldConfig(seed=42,population=4))
    occupied={a.position for a in w.agents.values()}
    a=w.agents[0]
    a.position=next(p for p,t in w.tiles.items() if p not in occupied and t.resource==Resource.FOOD)
    a.hunger=100; a.health=1
    result=w.step({0:Action.GATHER})
    assert 0 in result.deaths
    r=w.agent_rows()[0]
    assert not r['alive'] and r['food_gathered']==1 and r['lived_ticks']==1
    assert w.lost_inventory[Resource.FOOD]==1


def test_harvest_classification():
    assert production_class(9,0)=='insufficient'
    assert production_class(8,2)=='food_focused'
    assert production_class(2,8)=='wood_focused'
    assert production_class(7,3)=='mixed'


def test_snapshots_and_conservation():
    torch.set_num_threads(1)
    net=OrderActorCritic(EconomyActorCritic(),True)
    for mode in ('assigned','generalist'):
        for trade in (True,False):
            for h,m,people in run_horizons(43,[40,150],4,net,mode,12,trade):
                assert len(people)==4
                assert sum(r['alive'] for r in people)==m['population']
                assert sum(r['lived_ticks'] for r in people)==m['agent_ticks']
                for good in ('food','wood'):
                    assert sum(r[f'{good}_gathered'] for r in people)==m['total_gathered'][good]
                    assert sum(r[f'{good}_bought'] for r in people)==sum(r[f'{good}_sold'] for r in people)==m[f'{good}_trades']
                    used=m['total_consumed_food'] if good=='food' else m['wood_burned']
                    assert m['total_gathered'][good]==used+m['lost_inventory'][good]+m['agent_inventory'][good]
                assert m['money_supply']==400
                if not trade: assert m['trades']==0
