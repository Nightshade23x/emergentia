# Phase 6D — Independent validation

The Phase 6C selected checkpoints were evaluated on 20 new world seeds (72000–72019), with three policies crossed with the experience-based yield bonus enabled/disabled and trade enabled/disabled. The population is 20, and all trajectories start without food or wood. Endpoints at 600, 1000 and 2000 ticks share their trajectories; they are not independent samples. There are 240 trajectories and 720 world endpoint rows.

## Results at 2000 ticks

| Policy | Bonus | Trade survival | No-trade survival |
|---|---|---:|---:|
| Frozen generalist | Off | 98.25% | 88.00% |
| Frozen generalist | On | 99.75% | 92.75% |
| Trained control 025 | Off | 97.75% | 86.50% |
| Trained control 025 | On | 99.50% | 92.00% |
| Trained skills 075 | Off | 96.50% | 86.50% |
| Trained skills 075 | On | 99.00% | 92.75% |

All 36 aggregate rows passed inventory and currency balance checks, successful harvest plus bonus accounting, population/death counts, trade totals and classification counts. The aggregate checks do not substitute for checking individual records.

The bonus improves survival for all three policies at 2000 ticks, with and without trade. With bonuses and trade, frozen generalist completed 58,661 transactions and 51,175 harvest actions; trained skills completed 68,294 transactions and 46,484 harvest actions. The trained skills policy uses the market more and gathers less, but survival is slightly lower than the frozen policy in the same environment. These are descriptive results for selected checkpoints, not replicated training-seed evidence.

Persistent food/wood specialists are rare. In native skills with trade, four of 396 survivors qualify, but only 39 of 396 meet the minimum 10 successful harvests per 200-tick window over the three latest complete windows. The 4/39 conditional fraction must not be interpreted as the fraction of all survivors. The original logs contain window categories, not exact counts; a threshold sensitivity analysis needs replay/instrumentation. The next phase records exact food/wood window counts for future analysis. It is not necessary to claim specialisation to proceed with manufacturing.

Use the previously selected `runs/phase06c/skills_best.pt` (update 75) as the manufacturing warm start because of its high survival and market participation, not because it has the highest survival. Retain the frozen generalist and trained control as comparisons.
