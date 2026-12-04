import torch
from emergentia.economy_c import MixedWorld, AssistedTrainer, simulate, learner_observations
from emergentia.economy_neural import EconomyActorCritic
from emergentia.economy import EconomyConfig, MarketAction
from emergentia.model import WorldConfig


def test_balanced_reproducible_cohort():
    w=MixedWorld(WorldConfig(seed=42,population=20),EconomyConfig(),12,4,4)
    v=MixedWorld(WorldConfig(seed=42,population=20),EconomyConfig(),12,4,4)
    assert w.learners==v.learners and len(w.learners)==4
    assert len({w.capabilities[i] for i in w.learners})==2
    assert sum(w.capabilities[i]==w.capabilities[min(w.learners)] for i in w.learners)==2
    assert set(learner_observations(w)[0])==w.learners


def test_mixed_trade_attribution():
    w=MixedWorld(WorldConfig(population=4),EconomyConfig(),12,4,2)
    buyer=min(w.learners); seller=min(w.initial_ids-w.learners)
    w.step({buyer:MarketAction.BUY_FOOD_4,seller:MarketAction.SELL_FOOD_2})
    m=w.metrics()
    assert m['mixed']==m['neural_bought_food']==m['trades']==1
    assert m['neural_sold_food']==0 and m['money_supply']==400
    assert m['neural_agent_ticks']==2 and m['neural_survivors']==2


def test_ppo_only_collects_neural_rows():
    torch.set_num_threads(1)
    t=AssistedTrainer(1,8,4,None,'bridge',12,.02,1e-4,2)
    first=t.world.learners
    rows=t.collect(8)
    assert len(rows)==16 and {r['key'][1] for r in rows}==first
    assert len(t.completed)==1 and t.completed[0]['neural_agent_ticks']==16
    before=t.model.actor.weight.detach().clone()
    assert torch.isfinite(torch.tensor(t.update(rows))).all()
    assert not torch.equal(before,t.model.actor.weight)


def test_reset_when_all_learners_die():
    t=AssistedTrainer(2,600,4,None,'bridge',12,.02,1e-4,2)
    for i in t.world.learners:
        t.world.agents[i].health=1; t.world.warmth[i]=0
        from emergentia.model import Resource
        t.world.agents[i].inventory[Resource.WOOD]=0
    rows=t.collect(1)
    assert len(rows)==2 and all(r['boundary'] and r['next_value']==0 for r in rows)
    assert t.episode==1 and t.completed[0]['neural_survivors']==0


def test_all_neural_and_no_trade():
    torch.set_num_threads(1)
    w=simulate(42,8,4,4,EconomyActorCritic(),False)
    m=w.metrics()
    assert m['scripted_initial']==0 and m['trades']==0
    assert m['neural_agent_ticks']==m['agent_ticks']
