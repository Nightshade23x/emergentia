from collections import deque
from random import Random

from .model import Action, MOVEMENT, Resource


class RandomPolicy:
    """Untrained baseline; deliberately ignores the environment."""

    def __init__(self, seed: int):
        self.rng = Random(seed)

    def actions(self, agent_ids) -> dict[int, Action]:
        return {agent_id: self.rng.choice(tuple(Action)) for agent_id in sorted(agent_ids)}


    def choose_actions(self, world) -> dict[int, Action]:
        choices = tuple(Action) if world.config.survival else tuple(a for a in Action if a not in (Action.EAT, Action.REST))
        return {i: self.rng.choice(choices) for i in sorted(world.agents)}


class SurvivalPolicy:
    """Handwritten local-information benchmark, not a learned policy."""

    def __init__(self, seed: int, sight_radius: int = 6):
        self.rng = Random(seed)
        self.sight_radius = sight_radius

    def choose_actions(self, world) -> dict[int, Action]:
        occupied = {a.position for a in world.agents.values()}
        return {i: self._choose(world, world.agents[i], occupied) for i in sorted(world.agents)}

    def _choose(self, world, agent, occupied):
        food = agent.inventory[Resource.FOOD]
        if agent.hunger >= 30 and food:
            return Action.EAT
        if agent.energy <= 30:
            return Action.REST
        if food >= 3:
            return Action.REST if agent.energy < 95 else Action.WAIT
        tile = world.tiles[agent.position]
        if tile.resource == Resource.FOOD and tile.quantity:
            return Action.GATHER
        start = agent.position
        queue = deque([(start, None, 0)])
        visited = {start}
        directions = list(MOVEMENT.items())
        self.rng.shuffle(directions)
        while queue:
            pos, first, distance = queue.popleft()
            if distance >= self.sight_radius:
                continue
            for action, (dx, dy) in directions:
                dest = (pos[0] + dx, pos[1] + dy)
                if dest in visited or dest in occupied or not world.is_walkable(dest):
                    continue
                visited.add(dest)
                first_step = first or action
                tile = world.tiles[dest]
                if tile.resource == Resource.FOOD and tile.quantity:
                    return first_step
                queue.append((dest, first_step, distance + 1))
        options = [a for a, (dx, dy) in directions if world.is_walkable((start[0]+dx, start[1]+dy)) and (start[0]+dx, start[1]+dy) not in occupied]
        return self.rng.choice(options) if options else Action.REST
