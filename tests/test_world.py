import pytest

from emergentia.model import Action, Resource, Terrain, Tile, WorldConfig
from emergentia.policies import RandomPolicy
from emergentia.world import World


def small_world(**kwargs):
    world = World(WorldConfig(width=5, height=5, population=2, survival=False, **kwargs))
    for pos in world.tiles:
        world.tiles[pos] = Tile(Terrain.GRASS)
    world.agents[0].position = (1, 2)
    world.agents[1].position = (3, 2)
    return world


def test_seed_reproducibility():
    cfg = WorldConfig(seed=13, survival=False)
    a, b = World(cfg), World(cfg)
    pa, pb = RandomPolicy(14), RandomPolicy(14)
    for _ in range(100):
        assert a.step(pa.choose_actions(a)) == b.step(pb.choose_actions(b))
    assert a.tiles == b.tiles
    assert a.agents == b.agents
    assert a.metrics() == b.metrics()


def test_unique_walkable_spawn():
    world = World(WorldConfig(population=100))
    positions = [a.position for a in world.agents.values()]
    assert len(set(positions)) == 100
    assert all(world.is_walkable(p) for p in positions)


def test_movement_and_missing_actions():
    w = small_world()
    result = w.step({0: Action.NORTH})
    assert result.moved == 1 and result.blocked == 0
    assert w.agents[0].position == (1, 1)
    assert w.agents[1].position == (3, 2)


def test_water_and_bounds():
    w = small_world()
    w.agents[0].position = (0, 0)
    w.tiles[(1, 0)] = Tile(Terrain.WATER)
    assert w.step({0: Action.WEST}).blocked == 1
    assert w.step({0: Action.EAST}).blocked == 1
    assert w.agents[0].position == (0, 0)


def test_same_destination_conflict():
    w = small_world()
    result = w.step({0: Action.EAST, 1: Action.WEST})
    assert result.moved == 0 and result.blocked == 2
    assert w.agents[0].position == (1, 2)
    assert w.agents[1].position == (3, 2)


def test_initial_occupancy_blocks_move_even_when_other_leaves():
    w = small_world()
    w.agents[1].position = (2, 2)
    result = w.step({0: Action.EAST, 1: Action.EAST})
    assert result.moved == 1 and result.blocked == 1
    assert w.agents[0].position == (1, 2)
    assert w.agents[1].position == (3, 2)


def test_gather_and_depletion():
    w = small_world()
    w.tiles[(1, 2)] = Tile(Terrain.FOREST, Resource.WOOD, 1, 1)
    assert w.step({0: Action.GATHER}).gathered[Resource.WOOD] == 1
    assert w.step({0: Action.GATHER}).gathered[Resource.WOOD] == 0
    assert w.tiles[(1, 2)].quantity == 0
    assert w.agents[0].inventory[Resource.WOOD] == 1


def test_food_regrows_to_capacity_only():
    w = small_world(food_regrowth_interval=2)
    w.tiles[(1, 2)] = Tile(Terrain.GRASS, Resource.FOOD, 1, 2)
    assert w.step({0: Action.GATHER}).regrown_food == 0
    assert w.step({}).regrown_food == 1
    for _ in range(8):
        w.step({})
    assert w.tiles[(1, 2)].quantity == 2
    assert w.total_regrown_food == 2


def test_resource_accounting_and_positions_over_long_run():
    w = World(WorldConfig(population=40, seed=3, survival=False))
    p = RandomPolicy(4)
    initial = w.metrics()["world_resources"]
    for _ in range(500):
        w.step(p.choose_actions(w))
    m = w.metrics()
    for r in Resource:
        extra = m["total_regrown_food"] if r == Resource.FOOD else 0
        assert m["world_resources"][r.value] + m["agent_inventory"][r.value] == initial[r.value] + extra
        assert m["total_gathered"][r.value] == m["agent_inventory"][r.value]
    assert all(0 <= t.quantity <= t.capacity for t in w.tiles.values())
    positions = [a.position for a in w.agents.values()]
    assert len(positions) == len(set(positions))
    assert all(w.is_walkable(p) for p in positions)


def test_invalid_actions_do_not_advance_world():
    w = small_world()
    with pytest.raises(ValueError):
        w.step({99: Action.WAIT})
    with pytest.raises(ValueError):
        w.step({0: "east"})
    assert w.tick == 0


@pytest.mark.parametrize("kwargs", [{"width": 4}, {"population": 0}, {"food_regrowth_interval": 0}, {"population": 1000}, {"food_capacity": 0}])
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        WorldConfig(**kwargs)
