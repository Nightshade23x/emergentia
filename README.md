# Emergentia

An experimental artificial society simulator for studying emergent economic and social behaviour using multi-agent reinforcement learning.

Phase 2 adds hunger, energy, health, death, consumption and a rule-based survival benchmark. Neural learning and economic interactions are planned, not implemented.

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,view]"
.\.venv\Scripts\python.exe -m pytest -q
```

## Run

```powershell
python -m emergentia --policy random --steps 500
python -m emergentia --policy survival --steps 500
python -m emergentia --policy survival --render
python scripts/compare_survival.py
```

Viewer: Space pauses/resumes; N advances one tick while paused; arrows adjust speed; click an agent to inspect it; Esc closes. Use `--no-survival` for the original random world.

See [Phase 1](docs/phase-01.md) and [Phase 2](docs/phase-02.md).
