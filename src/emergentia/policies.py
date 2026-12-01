from random import Random

from .model import Action


class RandomPolicy:
    """Untrained baseline; deliberately ignores the environment."""

    def __init__(self, seed: int):
        self.rng = Random(seed)

    def actions(self, agent_ids) -> dict[int, Action]:
        return {agent_id: self.rng.choice(tuple(Action)) for agent_id in sorted(agent_ids)}
