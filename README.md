# Emergentia

An experimental artificial society simulator for studying emergent economic and social behaviour using multi-agent reinforcement learning.

Phase 1 implements a seeded grid world, simultaneous agent movement, gathering, food regrowth, a random baseline policy and a live viewer. No neural network, economy or survival incentives have been implemented yet.

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,view]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m emergentia --seed 42 --steps 200
.\.venv\Scripts\python.exe -m emergentia --seed 42 --render
```

Viewer: Space pauses/resumes; N advances one tick while paused; arrow keys adjust speed; click an agent to inspect its inventory; Esc closes.

See [Phase 1 design](docs/phase-01.md).
