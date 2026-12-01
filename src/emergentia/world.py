from collections import Counter
from random import Random
from typing import Mapping

from .model import Action, Agent, MOVEMENT, Position, Resource, StepResult, Terrain, Tile, WorldConfig


class World:
    """Deterministic grid environment. Decisions are supplied by external policies."""

    def __init__(self, config: WorldConfig):
        self.config = config
        self.tick = 0
        self.tiles: dict[Position, Tile] = {}
        self.agents: dict[int, Agent] = {}
        rng = Random(config.seed)
        positions = [(x, y) for y in range(config.height) for x in range(config.width)]
        rng.shuffle(positions)
        n = len(positions)
        water_end = n // 10
        forest_end = water_end + n // 5
        rock_end = forest_end + n // 10
        food_end = rock_end + n // 5
        for i, pos in enumerate(positions):
            if i < water_end:
                tile = Tile(Terrain.WATER)
            elif i < forest_end:
                tile = Tile(Terrain.FOREST, Resource.WOOD, config.wood_capacity, config.wood_capacity)
            elif i < rock_end:
                tile = Tile(Terrain.ROCK, Resource.STONE, config.stone_capacity, config.stone_capacity)
            elif i < food_end:
                tile = Tile(Terrain.GRASS, Resource.FOOD, config.food_capacity, config.food_capacity)
            else:
                tile = Tile(Terrain.GRASS)
            self.tiles[pos] = tile
        walkable = [pos for pos in positions if self.is_walkable(pos)]
        for agent_id, pos in enumerate(rng.sample(walkable, config.population)):
            self.agents[agent_id] = Agent(agent_id, pos)
        self.total_gathered = {resource: 0 for resource in Resource}
        self.total_regrown_food = 0

    def is_walkable(self, pos: Position) -> bool:
        return pos in self.tiles and self.tiles[pos].terrain != Terrain.WATER

    def step(self, actions: Mapping[int, Action]) -> StepResult:
        """Resolve one simultaneous turn. Missing actions wait; invalid actions fail.

        Moves into any initially occupied cell are blocked, even if its occupant
        moves away. All agents contesting the same empty destination are blocked.
        Gathering is from the agent's current tile; one unit per action.
        """
        if set(actions) - self.agents.keys():
            raise ValueError("Unknown agent ID")
        if any(not isinstance(action, Action) for action in actions.values()):
            raise ValueError("Actions must be Action enum values")
        occupied = {agent.position for agent in self.agents.values()}
        proposals: dict[int, Position] = {}
        blocked = 0
        for agent_id, agent in self.agents.items():
            action = actions.get(agent_id, Action.WAIT)
            if action not in MOVEMENT:
                continue
            dx, dy = MOVEMENT[action]
            x, y = agent.position
            dest = (x + dx, y + dy)
            if not self.is_walkable(dest) or dest in occupied:
                blocked += 1
            else:
                proposals[agent_id] = dest
        counts = Counter(proposals.values())
        moved = 0
        for agent_id, dest in proposals.items():
            if counts[dest] == 1:
                self.agents[agent_id].position = dest
                moved += 1
            else:
                blocked += 1
        gathered = {resource: 0 for resource in Resource}
        for agent_id, agent in self.agents.items():
            if actions.get(agent_id) != Action.GATHER:
                continue
            tile = self.tiles[agent.position]
            if tile.resource is not None and tile.quantity > 0:
                tile.quantity -= 1
                agent.inventory[tile.resource] += 1
                gathered[tile.resource] += 1
                self.total_gathered[tile.resource] += 1
        self.tick += 1
        regrown = 0
        if self.tick % self.config.food_regrowth_interval == 0:
            for tile in self.tiles.values():
                if tile.resource == Resource.FOOD and tile.quantity < tile.capacity:
                    tile.quantity += 1
                    regrown += 1
        self.total_regrown_food += regrown
        return StepResult(self.tick, moved, blocked, gathered, regrown)

    def metrics(self) -> dict:
        return {
            "tick": self.tick,
            "population": len(self.agents),
            "world_resources": {
                r.value: sum(t.quantity for t in self.tiles.values() if t.resource == r)
                for r in Resource
            },
            "agent_inventory": {
                r.value: sum(a.inventory[r] for a in self.agents.values()) for r in Resource
            },
            "total_gathered": {r.value: self.total_gathered[r] for r in Resource},
            "total_regrown_food": self.total_regrown_food,
        }
