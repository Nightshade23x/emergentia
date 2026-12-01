"""Local observations and a shared actor-critic policy; no survival heuristics."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .model import Action, Resource

ACTIONS = tuple(Action)
RADIUS = 2
CHANNELS = 5
OBS_DIM = 6 + (2 * RADIUS + 1)**2 * CHANNELS
SCHEMA = 1


def observations(world):
    ids = sorted(world.agents)
    x = np.zeros((len(ids), OBS_DIM), dtype=np.float32)
    occupied = {a.position for a in world.agents.values()}
    for i, aid in enumerate(ids):
        a = world.agents[aid]
        x[i, :6] = [a.health/100, a.hunger/100, a.energy/100,
                    *[min(a.inventory[r], 10)/10 for r in Resource]]
        ax, ay = a.position
        j = 6
        for dy in range(-RADIUS, RADIUS+1):
            for dx in range(-RADIUS, RADIUS+1):
                pos = (ax+dx, ay+dy)
                tile = world.tiles.get(pos)
                if tile is not None:
                    x[i,j] = world.is_walkable(pos)
                    x[i,j+1] = pos in occupied and pos != a.position
                    if tile.resource is not None:
                        x[i,j+2+list(Resource).index(tile.resource)] = tile.quantity/tile.capacity
                j += CHANNELS
    return ids, torch.from_numpy(x)


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.actor = nn.Linear(128, len(ACTIONS))
        self.critic = nn.Linear(128, 1)
        for layer in self.encoder:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=2**.5)
                nn.init.zeros_(layer.bias)
        for layer, gain in [(self.actor,.01),(self.critic,1.)]:
            nn.init.orthogonal_(layer.weight,gain=gain)
            nn.init.zeros_(layer.bias)

    def forward(self, obs):
        h = self.encoder(obs)
        return self.actor(h), self.critic(h).squeeze(-1)


def save_checkpoint(model, path, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'schema': SCHEMA, 'actions': [a.value for a in ACTIONS], 'model': model.state_dict(), 'metadata': metadata}, path)


def load_checkpoint(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data['schema'] != SCHEMA or data['actions'] != [a.value for a in ACTIONS]:
        raise ValueError('Incompatible checkpoint schema')
    model = ActorCritic()
    model.load_state_dict(data['model'])
    return model.eval()


class NeuralPolicy:
    def __init__(self, model, seed=42, greedy=False):
        self.model = model.eval()
        self.generator = torch.Generator().manual_seed(seed)
        self.greedy = greedy

    @torch.no_grad()
    def choose_actions(self, world):
        ids, obs = observations(world)
        if not ids:
            return {}
        logits, _ = self.model(obs)
        actions = logits.argmax(-1) if self.greedy else torch.multinomial(logits.softmax(-1), 1, generator=self.generator).squeeze(-1)
        return {aid: ACTIONS[action] for aid, action in zip(ids, actions.tolist())}
