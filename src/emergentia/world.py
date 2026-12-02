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
        food_end = rock_end + int(n * config.food_tile_fraction)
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
        self.total_consumed_food = 0
        self.total_wasted_relief = 0
        self.total_effective_relief = 0
        self.last_food_waste: dict[int, int] = {}
        self.total_deaths = 0
        self.lost_inventory = {resource: 0 for resource in Resource}
        self.death_ages: list[int] = []

    def is_walkable(self, pos: Position) -> bool:
        return pos in self.tiles and self.tiles[pos].terrain != Terrain.WATER

    def season(self, tick=None):
        length = self.config.season_half_length
        if not length:
            return "constant"
        tick = self.tick if tick is None else tick
        return "wet" if (max(0, tick-1) // length) % 2 == 0 else "dry"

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
        consumed = 0
        self.last_food_waste = {}
        deaths = []
        if self.config.survival:
            cfg = self.config
            for agent_id, agent in self.agents.items():
                action = actions.get(agent_id, Action.WAIT)
                agent.age += 1
                agent.hunger = min(100, agent.hunger + cfg.hunger_rate)
                if action in MOVEMENT:
                    agent.energy = max(0, agent.energy - cfg.move_energy_cost)
                elif action == Action.GATHER:
                    agent.energy = max(0, agent.energy - cfg.gather_energy_cost)
                elif action == Action.REST:
                    agent.energy = min(100, agent.energy + cfg.rest_energy_gain)
                elif action == Action.EAT and agent.inventory[Resource.FOOD] > 0:
                    agent.inventory[Resource.FOOD] -= 1
                    relief = min(agent.hunger, cfg.food_hunger_relief)
                    waste = cfg.food_hunger_relief - relief
                    self.last_food_waste[agent_id] = waste
                    self.total_wasted_relief += waste
                    self.total_effective_relief += relief
                    agent.hunger -= relief
                    consumed += 1
                damage = (cfg.starvation_damage if agent.hunger == 100 else 0)
                damage += cfg.exhaustion_damage if agent.energy == 0 else 0
                agent.health = max(0, agent.health - damage)
                if damage == 0 and agent.hunger <= 30 and agent.energy >= 50:
                    agent.health = min(100, agent.health + 1)
                if agent.health == 0:
                    deaths.append(agent_id)
            for agent_id in deaths:
                agent = self.agents.pop(agent_id)
                self.death_ages.append(agent.age)
                for r in Resource:
                    self.lost_inventory[r] += agent.inventory[r]
            self.total_consumed_food += consumed
            self.total_deaths += len(deaths)
        self.tick += 1
        regrown = 0
        if self.tick % self.config.food_regrowth_interval == 0 and self.season() != "dry":
            for tile in self.tiles.values():
                if tile.resource == Resource.FOOD and tile.quantity < tile.capacity:
                    tile.quantity += 1
                    regrown += 1
        self.total_regrown_food += regrown
        return StepResult(self.tick, moved, blocked, gathered, regrown, consumed, tuple(deaths))

    def metrics(self) -> dict:
        n = len(self.agents)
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
            "survival_enabled": self.config.survival,
            "initial_population": self.config.population,
            "deaths": self.total_deaths,
            "survival_fraction": n / self.config.population,
            "total_consumed_food": self.total_consumed_food,
            "total_wasted_relief": self.total_wasted_relief,
            "total_effective_relief": self.total_effective_relief,
            "food_waste_fraction": self.total_wasted_relief / (self.total_consumed_food * self.config.food_hunger_relief) if self.total_consumed_food else None,
            "agent_ticks": sum(self.death_ages) + sum(a.age for a in self.agents.values()),
            "season": self.season(),
            "lost_inventory": {r.value: self.lost_inventory[r] for r in Resource},
            "mean_health": round(sum(a.health for a in self.agents.values()) / n, 2) if n else None,
            "mean_hunger": round(sum(a.hunger for a in self.agents.values()) / n, 2) if n else None,
            "mean_energy": round(sum(a.energy for a in self.agents.values()) / n, 2) if n else None,
            "mean_lifetime_so_far": round((sum(self.death_ages) + sum(a.age for a in self.agents.values())) / self.config.population, 2),
        }
