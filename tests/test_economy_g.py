import torch
import pytest
from emergentia.economy import ECON_ACTIONS, MarketAction
from emergentia.economy_f import OrderActorCritic, OrderPolicy, simulate, observations_for
from emergentia.economy_neural import EconomyActorCritic
from emergentia.economy_g import (make_world, mechanism_observations, MechanismPolicy,
                                 run_horizons, flat_row, summarise)
from emergentia.model import Action, Resource


def test_baseline_exact_trajectory_both_schemas():
    torch.set_num_threads(1)
    base=EconomyActorCritic()
    for model in (base,OrderActorCritic(base,True)):
        w=make_world(42,4,'bridge',12,'baseline'); p=MechanismPolicy(model,42)
        from emergentia.economy_c import MixedWorld
        old=MixedWorld(w.config,w.economy,12,4,4); op=OrderPolicy(model,42)
        for _ in range(160):
            if not old.agents: break
            x,y=p.choose_actions(w),op.choose_actions(old)
            assert x==y
            assert w.step(x)==old.step(y)
            assert w.agents==old.agents and w.pending==old.pending and w.coins==old.coins
        assert w.ledger==old.ledger
        assert all(w.metrics()[k]==v for k,v in old.metrics().items())


def test_dedupe_only_exact_live_order_and_renewal():
    w=make_world(42,4,'bridge',2,'dedupe')
    model=EconomyActorCritic(); buy=MarketAction.BUY_FOOD_4
    w.step({0:buy}); posted=w.pending[0]
    for net in (model,OrderActorCritic(model,True)):
        ids,x=mechanism_observations(w,net); _,old=observations_for(w,net)
        i=ids.index(0); k=-len(ECON_ACTIONS)+ECON_ACTIONS.index(buy)
        assert x[i,k]==0 and old[i,k]==1
        old[i,k]=0
        assert torch.equal(x,old)
    with pytest.raises(ValueError): w.step({0:buy})
    w.step({0:Action.REST}); assert w.pending[0]==posted
    assert w.redundant_order(0) is None
    w.step({0:buy}); assert w.pending[0][-1]==3
    w.step({0:MarketAction.BUY_FOOD_2}); assert w.pending[0][2]==2


def test_recirculation_conservation_and_extinction():
    for mode in ('baseline','recirculate','combined'):
        w=make_world(42,4,'bridge',12,mode)
        w.coins[0]=101; w.coins[1]=99
        w.agents[0].health=1; w.agents[0].hunger=100
        result=w.step({}); assert result.deaths==(0,)
        assert sum(w.coins.values())+w.dead_coins==400
        if mode=='baseline': assert w.dead_coins==101
        else:
            assert w.dead_coins==0 and w.redistributed_coins==101
            assert w.coins=={1:132,2:134,3:134}
        for a in w.agents.values(): a.health=1; a.hunger=100
        w.step({}); assert not w.agents and w.dead_coins==400
        assert w.metrics()['money_supply']==400


def test_dedupe_policy_and_trade_disabled():
    torch.set_num_threads(1)
    model=OrderActorCritic(EconomyActorCritic(),True)
    for trade in (True,False):
        w=make_world(42,4,'bridge',12,'combined',trade); p=MechanismPolicy(model,42)
        for _ in range(80):
            if not w.agents: break
            acts=p.choose_actions(w); w.step(acts)
            assert sum(w.coins.values())+w.dead_coins==400
        assert w.identical_resubmissions==0
        if not trade: assert not w.ledger and not w.masked_opportunities
        else: assert w.masked_opportunities>0


def test_horizon_snapshots_match_separate_runs():
    torch.set_num_threads(1)
    model=EconomyActorCritic()
    result=list(run_horizons(44,[25,50],4,model,'baseline'))
    for h,m in result:
        old=simulate(44,h,4,4,model).metrics()
        assert all(m[k]==v for k,v in old.items())
    rows=[flat_row(dict(policy='test',condition='baseline',trade_enabled=True,seed=44,horizon=h),m) for h,m in result]
    s=summarise(rows); assert len(s)==2 and s[0]['worlds']==1 and s[0]['survival']==1
