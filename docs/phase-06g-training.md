# Phase 6G.2 — Regional adaptation

## Pilot findings (seeds 77000–77009)

All four policy/mode combinations were evaluated in dispersed and regional layouts, using the same ten world seeds and two endpoints on each trajectory. At 2,000 ticks:

| Policy/mode | Dispersed survivors | Regional survivors | Dispersed persistent (min 5) | Regional persistent (min 5) |
|---|---:|---:|---:|---:|
| Control/personal | 200 | 167 | 8 | 61 |
| Control/market | 198 | 163 | 8 | 70 |
| Market-trained/personal | 197 | 136 | 15 | 52 |
| Market-trained/market | 200 | 134 | 5 | 45 |

Each initial population is 200. Persistent means >=80% of food/wood gathering actions devoted to the same good in each of the latest three complete 200-tick windows, with >=5 such actions in each window. Report eligible counts and counts relative to both initial and surviving populations. This measure excludes mining and manufacturing and does not establish voluntary occupational choice or market dependence. Geographic access and selective mortality may explain part of the observed concentration. Market-trained/market stone/tool trades fell from 62/17 to 37/7, and tools crafted from 397 to 151. Personal mode retains food/wood trade. No overall trade ablation has been performed here.

## Matched training

`python -m emergentia.geography_train train` reuses FourGoodTrainer's original PPO collection, reward, action masks, fixed reference and update. Only world initialisation changes. At each episode boundary the trainer checks stock/currency/durability accounting and records separation and persistent counts. It saves the existing `four-good-v1` schema so the unmodified `geography evaluate` can load the models. All earlier modules remain unchanged.

Run dispersed and regional training from the same Phase 6F market_best checkpoint, market mode, seed 30000, 20 agents, horizon 1000, rollout 128, 100 updates, lr 0.0001, entropy 0.02, beta 1, GAE lambda 0.98. Use fresh output directories `runs/phase06g/dispersed20` and `runs/phase06g/regional20`. Compare frozen and both training conditions at matched updates 50 and 100 on fresh regional worlds (78000–78009), endpoints 1000 and 2000. Same update counts and hyperparameters, but not exactly equal agent transition counts due to different survival. Report results at both checkpoints, not only the best. Evaluate selected checkpoint subsequently on unseen seeds in both layouts and both market modes before concluding. Single training seed per condition limits generalisability.

Primary diagnostic: regional survival at 2,000 ticks; jointly report persistent counts (including initial-population denominator), resource access, external tool use and purchased stone attribution. Do not select solely on specialist percentage among survivors. No bonus or reward for specialisation, no change to 35% positional jitter or assigned roles.
