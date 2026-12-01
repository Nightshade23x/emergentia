# Phase 1: simulation foundations

## Research objective
Investigate how scarcity and economic institutions affect cooperation, conflict, specialisation and inequality in a synthetic multi-agent system. Results describe the simulated system, not real human societies.

## Current model
- Discrete 2D grid, seeded terrain and starting positions. Water is impassable; other terrain is walkable.
- Agents choose one action per tick: wait, move in four directions, gather.
- All decisions precede movement resolution. Moves into initially occupied cells, water or out of bounds are blocked. Every contender for the same destination is blocked. This deliberately forbids swaps and following into vacated cells, removing ID-based priority for contested movement.
- Gathering moves one resource unit from the current tile to an agent inventory. Food regenerates by one unit per depleted food tile at fixed intervals, capped by capacity. Wood and stone do not regenerate in Phase 1.
- The random policy deliberately ignores the world. Simulation and policy use separate seeded random generators. No training, rewards, needs, currency, markets, or social rules yet.
- The graphical viewer and headless simulation share the same world engine.

## Validation
Check reproducibility, movement constraints, collision resolution, inventory accounting, regeneration and long-run invariants. Test headless runs before adding learning.

## Next phase
Introduce hunger, energy, consumption, health and survival rewards. Define local observations, action legality, episode termination and a heuristic baseline. After validating these rules, implement a trainable PyTorch policy and a multi-agent RL adapter. Keep trade and conflict out until the survival baseline is measurable.

## Later research
Add currency and voluntary trade, production chains, social interaction, reputation and institutional rules incrementally. Compare learned policies against random and heuristic baselines across seeds and held-out environments. Report multiple metrics and failure cases; do not assume cooperative behaviour will emerge.
