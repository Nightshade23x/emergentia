# Phase 4 — Resource efficiency and generalisation

## Research objective

Compare frozen Phase 3 agents, rule-based and random benchmarks, and neural agents adapted to environmental variability. Test whether explicit consumption and wasted-relief penalties improve resource efficiency without sacrificing survival. No economic mechanics are introduced yet.

## Treatments

All scenarios retain the same 131-feature observation schema, eight actions, and network architecture. Existing checkpoints are compatible. With a base population of 20:

| Scenario | Food tile fraction (rounded down) | Regrowth interval | Population | Season |
|---|---:|---:|---:|---|
| standard | 0.20 | 10 | 20 | constant |
| scarcity | 0.08 | 40 | 20 | constant |
| seasonal | 0.12 | 20 | 20 | 200 wet ticks, then 200 dry ticks, repeating |
| crowded | 0.20 | 10 | 40 | constant |

Regrowth is one unit per eligible food tile at each interval, capped by capacity. During dry ticks no regeneration occurs; food already present remains available. Crowded doubles the base population supplied by `--agents`. Season is not explicitly provided to the network; agents observe local resource availability. This is a partially observable environment with a feed-forward policy, not a recurrent memory model.

## Reward and measurement

The Phase 3 reward remains intact. For each successful meal, subtract `food_cost + waste_cost * wasted_relief / food_hunger_relief`. Wasted relief is the nominal meal relief minus the actual reduction of hunger after that tick's metabolism. Empty-inventory eating attempts do not incur the additional penalty. A zero-cost run is the comparison treatment.

Metrics: survival fraction, mean lifetime (restricted to the evaluation horizon), consumed food, food per 100 living-agent ticks, and wasted-relief fraction (weighted by food consumed). Low consumption alone is not success; evaluate survival and lifetime alongside waste. Food waste here means unused hunger relief, not physically discarded inventory.

## Training and evaluation

Use distinct output directories. `--warm-start` restores model weights only, not optimizer, RNG or episode state. Mixed training shuffles all four scenarios once per block of four episodes, using an independent seeded RNG. Each episode has a new world seed. Episodes can end on extinction or time limit. The crowded scenario produces more samples per tick, so training transitions need not be equal across treatments even with matched PPO updates.

```powershell
python -m emergentia.training --scenario mixed --warm-start runs/phase03/latest.pt --updates 200 --horizon 800 --seed 12000 --food-cost 0.02 --waste-cost 0.08 --out runs/phase04/efficient
python -m emergentia.training --scenario mixed --warm-start runs/phase03/latest.pt --updates 200 --horizon 800 --seed 12000 --out runs/phase04/control
python scripts/evaluate_scenarios.py --checkpoint phase03 runs/phase03/latest.pt --checkpoint mixed_control runs/phase04/control/latest.pt --checkpoint efficient runs/phase04/efficient/latest.pt --steps 1000 --out runs/phase04/evaluation
```

Default evaluation seeds 30200–30209 are separate from training and the initial pilot stress test (30100–30101). The evaluator writes raw.csv and summary.csv. Aggregates pool counts rather than averaging undefined ratios; extinct runs have no final health/hunger and are included in survival and lifetime. Train multiple independent seeds before making strong claims about algorithm superiority. The control comparison isolates the reward change in design, but stochastic trajectories and episode lengths can differ.

## Initial pilot stress test

Frozen 60-update Phase 3 pilot, two seeds 30100–30101, 1000-tick horizon. Survival: standard 70%, scarcity 2.5%, seasonal 15%, crowded 52.5%. Corresponding rule-based survival: 100%, 95%, 100%, 92.5%. These are diagnostic results, not results from the user's 200-update checkpoint or the new efficient policy.

## Limitations

No exact training resumption, no money or trade yet, and no guarantee that the selected costs will improve performance. Final conclusions require local training and held-out evaluation. The graphical viewer was syntax-checked, not launched in the build environment.
