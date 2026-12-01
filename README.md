# Emergentia

An experimental artificial society simulator for studying emergent economic and social behaviour using multi-agent reinforcement learning.

Phase 3 adds a custom PyTorch actor-critic network, parameter-shared PPO, checkpoints and neural-policy evaluation. Economic and social interactions are planned.

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,view,neural]"
.\.venv\Scripts\python.exe -m pytest -q
```

## Run

```powershell
python -m emergentia --policy survival --render
python -m emergentia.training --updates 200 --out runs/phase03
python -m emergentia --policy neural --checkpoint runs/phase03/latest.pt --seed 20100 --render
python scripts/evaluate_neural.py --checkpoint runs/phase03/latest.pt
```

Viewer: Space pauses/resumes; N advances one tick while paused; arrows adjust speed; click an agent to inspect it; Esc closes. Use `--no-survival` with the random policy for Phase 1 compatibility.

See [Phase 1](docs/phase-01.md), [Phase 2](docs/phase-02.md) and [Phase 3](docs/phase-03.md).
