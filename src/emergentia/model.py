from dataclasses import dataclass, field
from enum import Enum

Position = tuple[int, int]


class Resource(str, Enum):
    FOOD = "food"
    WOOD = "wood"
    STONE = "stone"


class Terrain(str, Enum):
    GRASS = "grass"
    FOREST = "forest"
    ROCK = "rock"
    WATER = "water"


class Action(str, Enum):
    WAIT = "wait"
    NORTH = "north"
    SOUTH = "south"
    WEST = "west"
    EAST = "east"
    GATHER = "gather"
    EAT = "eat"
    REST = "rest"


MOVEMENT = {
    Action.NORTH: (0, -1),
    Action.SOUTH: (0, 1),
    Action.WEST: (-1, 0),
    Action.EAST: (1, 0),
}


@dataclass(frozen=True)
class WorldConfig:
    width: int = 32
    height: int = 24
    population: int = 20
    seed: int = 42
    food_regrowth_interval: int = 10
    food_capacity: int = 5
    wood_capacity: int = 8
    stone_capacity: int = 8
    survival: bool = True
    hunger_rate: int = 1
    food_hunger_relief: int = 30
    move_energy_cost: int = 2
    gather_energy_cost: int = 3
    rest_energy_gain: int = 6
    starvation_damage: int = 4
    exhaustion_damage: int = 2
    food_tile_fraction: float = 0.20
    season_half_length: int = 0

    def __post_init__(self):
        if not 0 <= self.food_tile_fraction <= .6 or self.season_half_length < 0:
            raise ValueError("Invalid food fraction or season length")
        if min(self.hunger_rate, self.food_hunger_relief, self.move_energy_cost,
               self.gather_energy_cost, self.rest_energy_gain, self.starvation_damage,
               self.exhaustion_damage) < 1:
            raise ValueError("Survival parameters must be positive")
        if self.width < 5 or self.height < 5:
            raise ValueError("World dimensions must be at least 5 x 5")
        if self.population < 1:
            raise ValueError("Population must be positive")
        if self.food_regrowth_interval < 1:
            raise ValueError("Regrowth interval must be positive")
        if min(self.food_capacity, self.wood_capacity, self.stone_capacity) < 1:
            raise ValueError("Resource capacities must be positive")
        if self.population > self.width * self.height - (self.width * self.height) // 10:
            raise ValueError("Population exceeds walkable tiles")


@dataclass
class Tile:
    terrain: Terrain
    resource: Resource | None = None
    quantity: int = 0
    capacity: int = 0


@dataclass
class Agent:
    id: int
    position: Position
    inventory: dict[Resource, int] = field(
        default_factory=lambda: {resource: 0 for resource in Resource}
    )

    health: int = 100
    hunger: int = 0
    energy: int = 100
    age: int = 0


@dataclass(frozen=True)
class StepResult:
    tick: int
    moved: int
    blocked: int
    gathered: dict[Resource, int]
    regrown_food: int
    consumed_food: int = 0
    deaths: tuple[int, ...] = ()
