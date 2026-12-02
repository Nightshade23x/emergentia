"""Named, reproducible environmental treatments; baseline is Phase 3 unchanged."""
from dataclasses import replace
from .model import WorldConfig

SCENARIOS = ("standard", "scarcity", "seasonal", "crowded")


def scenario_config(name, base=None):
    base = base if base is not None else WorldConfig()
    if name == "standard":
        return base
    if name == "scarcity":
        return replace(base, food_tile_fraction=.08, food_regrowth_interval=40)
    if name == "seasonal":
        return replace(base, food_tile_fraction=.12, food_regrowth_interval=20, season_half_length=200)
    if name == "crowded":
        return replace(base, population=base.population * 2)
    raise ValueError(f"Unknown scenario: {name}")
