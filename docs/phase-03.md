# Phase 3 — Neural survival

The existing simulation rules are unchanged. A shared, independently executed neural policy controls all agents. This is parameter-shared multi-agent PPO with local observations and local critics, not MAPPO with a centralized critic. Agents share weights but receive their own observations and sample their own actions. They do not have individual networks or persistent memory yet.

## Observation and architecture

Each observation contains six normalized self-state features (health, hunger, energy, food, wood, stone; inventories capped at 10 for perception) and a 5 × 5 local grid with five channels (walkable, other agent present, food fraction, wood fraction, stone fraction). Outside-map cells are zeros. The input is 131-dimensional; two 128-unit tanh layers feed an eight-logit actor and scalar critic. The network has 34,569 trainable parameters. No action masks or scripted survival decisions are used.

## Reward and training

Base reward is +0.1 for surviving a tick, −5 on death. Potential shaping uses `gamma * Phi(next) - Phi(current)` where `Phi = 1.5*(1-hunger/100) + 0.5*energy/100 + 0.5*health/100 + 0.5*min(food,3)/3`; terminal potential is zero. This supplies a learning signal without a scripted policy, but the reward design is an experimenter's choice and does not establish that behaviour emerges independently of incentives. Discount gamma=.99, GAE lambda=.95, PPO clip=.2, entropy coefficient=.01, value coefficient=.5, Adam lr=.0003, 4 epochs, minibatch size 256, gradient norm clip=.5. GAE is computed separately for each agent and episode. Dead agents have zero bootstrap; time-limit truncations bootstrap their value and end the advantage trace. Rollout boundaries bootstrap but truncate the trace. All agents contribute data, and environments reset at 512 ticks or extinction by default. World seeds increment from 10000 by episode. Training is CPU-based.

## Reproduction

```powershell
python -m pip install -e ".[dev,view,neural]"
python -m pytest -q
python -m emergentia.training --updates 5 --out runs/smoke
python -m emergentia.training --updates 200 --out runs/phase03
python -m emergentia --policy neural --checkpoint runs/phase03/latest.pt --seed 20100 --render
python scripts/evaluate_neural.py --checkpoint runs/phase03/latest.pt --seeds 20100 20101 20102 20103 20104 20105 20106 20107 20108 20109
```

Use a new output directory for each run; training overwrites its CSV and checkpoint filenames if reused. Checkpoints contain model weights, action schema and basic metadata, not optimizer or RNG state; training cannot resume exactly from these files. Evaluation uses sampled actions by default; `--greedy` is a separate experiment. Do not select checkpoints using final test seeds. World seeds must be disjoint from training seeds. The rule-based policy has a larger search radius (6 Manhattan steps), so comparisons are benchmarks, not perception-matched ablations.

## Development pilot

CPU PyTorch 2.10.0, seed 10000, 60 updates, rollout 128, horizon 512, population 20. Recent training survival at the final update: .72 (last ten completed episodes). Frozen-policy development evaluation at 500 ticks on seeds 20000, 20001, 20002: random 0/60, scripted 60/60, neural 44/60. Neural survivors per seed: 15, 12, 17. Neural agents ate substantially more food than the benchmark; efficiency and longer horizons need further study. These are exploratory results, not a statistically robust or final held-out evaluation. Use fresh seeds and multiple training seeds for stronger evidence. No claim is made that neural agents have mastered survival.
