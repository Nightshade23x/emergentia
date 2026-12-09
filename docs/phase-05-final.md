# Phase 5 — Final economic validation (9 December 2026)

## Selected policy and environment

- `runs/phase05h/target_best.pt`: copy of `runs/phase05h/target20/update-0025.pt`.
- 20 neural agents, 10 assigned food producers and 10 assigned wood producers; no scripted agents.
- Zero initial food and wood, 100 coins per agent; persistent orders with TTL 12 and redundant identical order masking (`dedupe`). Estates remain inaccessible.
- Shared stochastic actor-critic with pending-order observations; PPO with fixed-reference KL, GAE lambda 0.98, unchanged survival-based reward. Target training seed 25000; horizon 1000, rollout 128, learning rate 0.0001, entropy 0.02, beta 1. Selected at update 25 from 100 updates.
- Selection worlds 67000–67019; independent validation worlds 68000–68019. See `results/phase05h/target_comparison_summary.csv` and `results/phase05h/final_validation_summary.csv` for provenance. Endpoints on each trajectory are nested, not independent samples.

## Independent validation (trade enabled)

| Policy | 600 ticks | 1000 ticks | 2000 ticks |
|---|---:|---:|---:|
| Phase 5F frozen | 69.25% | 47.75% | 7.50% |
| Phase 5G bridge best | 85.75% | 68.50% | 33.00% |
| Phase 5H target best | 91.25% | 82.75% | 52.75% |

Final policy: 365, 331 and 211 survivors out of 400 respectively. Selection results were 88.50%, 78.25%, 52.25%. Combined descriptive results are 89.875%, 80.50%, 52.50% (selection and validation should not be treated as a single held-out estimate). At 1000 ticks food and wood producer survival was 87% and 78.5%, respectively. All development thresholds were exceeded on the independent worlds. At 2000 ticks mean observed lifetime was 1609.4875 ticks, 33962 trades, 115 cold deaths, and 74 other deaths.

Trade disabled: zero survival for all three policies at all endpoints; final policy mean lifetime 136.1875 ticks. This is a fixed-policy intervention in an environment with imposed complementary production capabilities; it does not demonstrate emergent trade dependency.

## Resource and currency accounting

Across the 20 final-policy trade-enabled validation worlds at 2000 ticks:

| Resource | Starting | Gathered | Consumed/burned | Lost at death | Final agent inventory |
|---|---:|---:|---:|---:|---:|
| Food | 0 | 24571 | 23458 | 265 | 848 |
| Wood | 0 | 22113 | 21575 | 9 | 529 |

Both aggregate balances close exactly. Mean estate 922.75 and circulating money 1077.25 sum to the initial 2000 coins per world. 90 of 211 survivors have no wood at the endpoint. Positive aggregate production does not establish access to resources for every agent.

## Interpretation and limitations

Phase 5 established finite-horizon monetary trade and survival under fixed roles. Redundant-order prevention is an imposed market constraint rather than a learned strategy. Checkpoint selection and validation involve one training lineage; independently trained policies and world-level uncertainty estimates are outstanding. The 2000-tick endpoint is not indefinite sustainability and world-level agent outcomes are correlated. No direct reward for trading or wealth was added. Phase 6 should test unrestricted production with a no-skill generalist control before introducing experience-based efficiency or manufactured resources.
