import pytest
from emergentia.model import WorldConfig, Resource, Action
from emergentia.world import World
from emergentia.scenarios import SCENARIOS, scenario_config


def test_scenario_counts_and_determinism():
    standard=World(scenario_config('standard'))
    scarce=World(scenario_config('scarcity'))
    assert sum(t.resource==Resource.FOOD for t in standard.tiles.values())==153
    assert sum(t.resource==Resource.FOOD for t in scarce.tiles.values())==61
    assert scarce.tiles==World(scenario_config('scarcity')).tiles
    assert len(World(scenario_config('crowded')).agents)==40


def test_season_regrowth_boundary():
    w=World(WorldConfig(food_regrowth_interval=2, season_half_length=4))
    tile=next(t for t in w.tiles.values() if t.resource==Resource.FOOD)
    tile.quantity=0
    for _ in range(4): w.step({})
    assert tile.quantity==2 and w.season()=='wet'
    for _ in range(4): w.step({})
    assert tile.quantity==2 and w.season()=='dry'
    for _ in range(2): w.step({})
    assert tile.quantity==3 and w.season()=='wet'


def test_waste_and_effective_relief():
    w=World(WorldConfig(population=1))
    a=w.agents[0]; a.inventory[Resource.FOOD]=2; a.hunger=9
    w.step({0:Action.EAT})
    assert w.last_food_waste=={0:20}
    a.hunger=50
    w.step({0:Action.EAT})
    assert w.last_food_waste=={0:0}
    assert w.total_effective_relief==40 and w.total_wasted_relief==20
    assert w.metrics()['food_waste_fraction']==pytest.approx(1/3)
    w.step({0:Action.EAT})
    assert w.last_food_waste=={} and w.total_consumed_food==2


def test_mixed_training_and_penalty():
    torch=pytest.importorskip('torch')
    from emergentia.training import Trainer
    torch.set_num_threads(1)
    cfg=WorldConfig(population=3)
    t=Trainer(cfg,100,horizon=2,scenario='mixed')
    t.collect(8)
    assert set(m['scenario'] for m in t.completed)==set(SCENARIOS)
    # Same model, actions, and world; only actual food consumption changes reward.
    a=Trainer(cfg,123,horizon=8)
    b=Trainer(cfg,123,horizon=8,food_cost=.02,waste_cost=.08)
    for trainer in (a,b):
        for agent in trainer.world.agents.values():
            agent.inventory[Resource.FOOD]=1
        with torch.no_grad():
            trainer.model.actor.weight.zero_(); trainer.model.actor.bias.fill_(-100.)
            from emergentia.neural import ACTIONS
            trainer.model.actor.bias[ACTIONS.index(Action.EAT)]=100.
    ar=a.collect(1); br=b.collect(1)
    assert all(x['reward']-y['reward']==pytest.approx(.02+.08*29/30) for x,y in zip(ar,br))


@pytest.mark.parametrize('name', SCENARIOS)
def test_food_accounting_under_stress(name):
    from emergentia.policies import SurvivalPolicy
    w=World(scenario_config(name))
    initial=w.metrics()['world_resources']['food']
    policy=SurvivalPolicy(43)
    for _ in range(500): w.step(policy.choose_actions(w))
    m=w.metrics()
    assert initial+m['total_regrown_food']==m['world_resources']['food']+m['agent_inventory']['food']+m['lost_inventory']['food']+m['total_consumed_food']
    assert m['total_effective_relief']+m['total_wasted_relief']==m['total_consumed_food']*w.config.food_hunger_relief
    assert m['agent_ticks']==sum(w.death_ages)+sum(a.age for a in w.agents.values())
