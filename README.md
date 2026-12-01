# Emergentia

An experimental artificial society simulator built with multi-agent reinforcement learning. Emergentia investigates how autonomous neural agents learn to survive, cooperate, compete and develop economic behaviour under different environmental conditions and incentives.

The long-term goal is to create an interactive research laboratory for studying emergent social and economic systems without hardcoding individual strategies or relying on external AI APIs.

## Current features

- Reproducible, procedurally generated grid worlds with renewable and finite resources.
- Autonomous agents with hunger, energy, health, inventories and mortality.
- Random and rule-based survival benchmarks.
- Custom PyTorch actor-critic neural network and parameter-shared Proximal Policy Optimization (PPO).
- Local observations and independently sampled actions for each agent.
- Training checkpoints, experiment logs and evaluation on unseen world seeds.
- Interactive Pygame viewer with individual agent inspection and adjustable simulation speed.

## Neural architecture

The current policy receives 131 input features, including a local 5 × 5 view and the agent's biological state and inventory. Two hidden layers of 128 units feed an actor head with eight possible actions and a critic head estimating expected discounted return.

All agents currently share the same 34,569-parameter network while acting independently using their own observations. The network is trained through interaction with the simulation rather than imitation of the rule-based benchmark.

## Preliminary results

A policy trained for 200 PPO updates was evaluated on ten previously unseen world seeds (20100–20109), with 20 initial agents and 500 simulation ticks per world.

| Policy | Survivors | Survival rate | Total food consumed |
| --- | ---: | ---: | ---: |
| Random | 0 / 200 | 0% | 1,078 |
| Rule-based | 194 / 200 | 97% | 3,104 |
| Neural (PPO) | 200 / 200 | 100% | 11,602 |

The learned policy achieved complete survival in this evaluation, but consumed approximately 3.74 times as much food as the rule-based benchmark. Improving resource efficiency and testing robustness under scarcity are priorities for subsequent experiments.

These preliminary results are from a single trained policy evaluated on ten worlds, not evidence of universal generalisation or statistically significant superiority.

## Installation

Python 3.12 is recommended. From the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,view,neural]"
```

## Running the simulation

Random baseline:

```powershell
python -m emergentia --policy random --seed 42 --render
```

Rule-based benchmark:

```powershell
python -m emergentia --policy survival --seed 42 --render
```

Train a neural policy:

```powershell
python -m emergentia.training --updates 200 --out runs/phase03
```

Visualise trained agents:

```powershell
python -m emergentia --policy neural --checkpoint runs/phase03/latest.pt --seed 20100 --render
```

Evaluate the policy:

```powershell
python scripts/evaluate_neural.py --checkpoint runs/phase03/latest.pt --seeds 20100 20101 20102 20103 20104 20105 20106 20107 20108 20109
```

The viewer supports pausing with Space, single-step advancement with N while paused, speed adjustment with the arrow keys and individual agent inspection by clicking an agent. Press Esc to close it.

## Tests

```powershell
python -m pytest -q
```

## Development roadmap

- [x] Simulation foundations and live visualisation
- [x] Biological survival mechanics
- [x] Neural actor-critic agents and PPO training
- [ ] Multi-agent learning, resource efficiency and generalisation
- [ ] Currency, markets and voluntary trade
- [ ] Production chains and economic specialisation
- [ ] Cooperation, competition, conflict and reputation
- [ ] Property, taxation and governance
- [ ] Population dynamics and competing societies
- [ ] Interactive research dashboard and controlled experiments

## Technical documentation

- [Phase 1 — Simulation foundations](docs/phase-01.md)
- [Phase 2 — Biological survival](docs/phase-02.md)
- [Phase 3 — Neural intelligence](docs/phase-03.md)

## Technology

Python, PyTorch, NumPy, Pygame CE and pytest.

**Status:** Active development. Economic and social mechanics are planned; the current implementation focuses on neural survival behaviour.
