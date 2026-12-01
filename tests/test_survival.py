import pytest
from emergentia.model import Action, Resource, WorldConfig
from emergentia.world import World
from emergentia.policies import RandomPolicy, SurvivalPolicy


def make_world(**kwargs):
    return World(WorldConfig(width=5, height=5, population=1, **kwargs))


def test_hunger_and_age():
    w = make_world()
    w.step({})
    assert (w.agents[0].hunger, w.agents[0].age) == (1, 1)


def test_eating_and_empty_inventory():
    w = make_world()
    a = w.agents[0]
    a.hunger = 60
    a.inventory[Resource.FOOD] = 1
    assert w.step({0: Action.EAT}).consumed_food == 1
    assert a.hunger == 31 and a.inventory[Resource.FOOD] == 0
    assert w.step({0: Action.EAT}).consumed_food == 0
    assert a.hunger == 32


def test_energy_rest_and_caps():
    w = make_world()
    a = w.agents[0]
    w.step({0: Action.GATHER})
    assert a.energy == 97
    w.step({0: Action.REST})
    assert a.energy == 100


def test_starvation_death_and_lost_inventory():
    w = make_world()
    a = w.agents[0]
    a.hunger, a.health = 99, 4
    a.inventory[Resource.WOOD] = 3
    assert w.step({}).deaths == (0,)
    assert not w.agents and w.total_deaths == 1
    assert w.lost_inventory[Resource.WOOD] == 3
    assert w.metrics()['mean_health'] is None
    assert w.metrics()['mean_lifetime_so_far'] == 1
    w.step({})
    assert w.total_deaths == 1


def test_exhaustion_and_recovery():
    w = make_world()
    a = w.agents[0]
    a.energy = 1
    w.step({0: Action.GATHER})
    assert a.energy == 0 and a.health == 98
    a.energy = 60
    w.step({0: Action.REST})
    assert a.health == 99


@pytest.mark.parametrize('policy_class', [RandomPolicy, SurvivalPolicy])
def test_resource_conservation_survival(policy_class):
    w = World(WorldConfig(population=20))
    p = policy_class(43)
    initial = w.metrics()['world_resources']
    for _ in range(500):
        w.step(p.choose_actions(w))
    m = w.metrics()
    assert m['population'] + m['deaths'] == 20
    for r in Resource:
        consumed = m['total_consumed_food'] if r == Resource.FOOD else 0
        regrown = m['total_regrown_food'] if r == Resource.FOOD else 0
        assert m['world_resources'][r.value] + m['agent_inventory'][r.value] + m['lost_inventory'][r.value] + consumed == initial[r.value] + regrown
        assert m['total_gathered'][r.value] == m['agent_inventory'][r.value] + m['lost_inventory'][r.value] + consumed


def test_survival_policy_eats_and_rests():
    w = make_world()
    p = SurvivalPolicy(1)
    a = w.agents[0]
    a.hunger = 50
    a.inventory[Resource.FOOD] = 1
    assert p.choose_actions(w)[0] == Action.EAT
    a.inventory[Resource.FOOD] = 0
    a.energy = 10
    assert p.choose_actions(w)[0] == Action.REST


def test_survival_reproducibility():
    a, b = World(WorldConfig()), World(WorldConfig())
    pa, pb = SurvivalPolicy(43), SurvivalPolicy(43)
    for _ in range(200):
        assert a.step(pa.choose_actions(a)) == b.step(pb.choose_actions(b))
    assert a.metrics() == b.metrics()
    assert a.agents == b.agents
