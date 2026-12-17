"""Pure, deterministic local-conflict resolution for Phase 7D."""
from dataclasses import dataclass
from enum import Enum
from random import Random

from .model import MOVEMENT, Resource

GOODS = (Resource.FOOD, Resource.WOOD)
ConflictAction = Enum(
    'ConflictAction',
    {**{f'STEAL_{g.name}_{d.name}': f'steal_{g.value}_{d.value}'
        for g in GOODS for d in MOVEMENT},
     **{f'STRIKE_{d.name}': f'strike_{d.value}' for d in MOVEMENT},
     'GUARD': 'guard'},
    type=str,
)
THEFTS = {ConflictAction[f'STEAL_{g.name}_{d.name}']: (g, d)
          for g in GOODS for d in MOVEMENT}
STRIKES = {ConflictAction[f'STRIKE_{d.name}']: d for d in MOVEMENT}
STRIKE_DAMAGE = 5


@dataclass(frozen=True)
class Intent:
    actor: int
    target: int
    good: Resource | None  # None denotes a strike.


@dataclass(frozen=True)
class Outcome:
    intent: Intent
    status: str
    units: int = 0
    damage: int = 0


def resolve(intents, guards, stock, health, reserved, *, seed, tick):
    """Allocate against *initial* stock and health, never against incoming goods.

    A voluntary gift declared by its owner reserves one original unit before
    theft. Guarding blocks all incoming hostile choices for that tick.
    A separate per-tick RNG breaks contention without changing market RNG.
    Returns outcomes in canonical actor order, independent of input order.
    """
    budget = {k: v - reserved.get(k, 0) for k, v in stock.items()}
    if any(v < 0 for v in budget.values()):
        raise ValueError('Gift reservation exceeds original inventory')
    damage_left = {i: max(0, v - 1) for i, v in health.items()}
    ordered = sorted(intents, key=lambda x: x.actor)
    if len({x.actor for x in ordered}) != len(ordered):
        raise ValueError('An agent may make only one hostile choice')
    for x in ordered:
        if x.actor == x.target or x.actor not in health or x.target not in health:
            raise ValueError('Invalid conflict participants')
        if x.actor in guards:
            raise ValueError('Cannot guard and attack in the same tick')
        if x.good is not None and (x.good not in GOODS or stock.get((x.target, x.good), 0) <= 0):
            raise ValueError('Theft requires target stock in the initial snapshot')
        if x.good is None and health[x.target] <= 1:
            raise ValueError('Strike requires target health above the floor')
    Random((seed + 7919) * 1000003 + tick).shuffle(ordered)
    outcomes = []
    for x in ordered:
        if x.target in guards:
            outcome = Outcome(x, 'guarded')
        elif x.good is not None:
            key = (x.target, x.good)
            if budget[key]:
                budget[key] -= 1
                outcome = Outcome(x, 'stolen', units=1)
            else:
                outcome = Outcome(x, 'stock_unavailable')
        else:
            amount = min(STRIKE_DAMAGE, damage_left[x.target])
            damage_left[x.target] -= amount
            outcome = (Outcome(x, 'struck', damage=amount) if amount
                       else Outcome(x, 'health_floor'))
        outcomes.append(outcome)
    return sorted(outcomes, key=lambda x: x.intent.actor)
