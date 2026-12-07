# Phase 5E.1 — Credit assignment and research viewer

## Controlled experiment

`economy_e` extends Phase 5D with configurable GAE lambda (`--gae-lambda`, default 0.95). Gamma remains 0.99; the reward, action masks, economy, architecture, reference KL and rollout collection are unchanged. Compare lambda 0.95 vs 0.98 at 14 learners, identical starting checkpoint, training seed, 100 updates and 128-tick rollouts. Compare matched checkpoints using fresh evaluation worlds and assess both neural and scripted survival, total survival and fully neural transfer. Higher lambda extends the weighting of future TD residuals within a rollout, not the underlying discounted objective; it may increase variance. Neither policy improvement nor causality is guaranteed by one training seed.

Checkpoints remain `economy-v1` and can be evaluated with `economy_c`. Config and checkpoint metadata record lambda, gamma and reference SHA256. Use distinct output directories. The frozen reference equals the starting checkpoint for both arms. No change to own-order observations or estate rules yet.

## Research viewer

`python -m emergentia.research_viewer --checkpoint runs/phase05d/anchored16_best.pt --learners 14 --seed 60000 --steps 600`

Starts paused. Space toggles running; N advances exactly one tick while paused; arrows change speed; click an agent or Tab to select; I toggles IDs; Esc closes. Purple agents are neural, cyan scripted; ring colour indicates gathering capability. Small bars represent health. Trade lines show seller-to-buyer positions at the start of the transaction tick, with a marker on the buyer end. The inspector shows the most recently attempted action, current pending order, health/hunger/energy/warmth, inventory, coins and the seven highest currently feasible action probabilities for neural agents. Probabilities are for the current state, not a causal explanation or the probabilities of the previous sampled action. Simulation stops at extinction or the specified step cap; no automatic reset. The original viewer remains available. Default layout targets the standard 32x24 world and a desktop display.

For time-series diagnostics, add `--headless --out runs/phase05e/trace14 --interval 25`. The timeline includes initial/final snapshots, survival, resource gathering and consumption, inventory totals, zero-stock and zero-coin counts, cash circulation, order activity, cumulative directed resource flows and money flows between cohorts. Direction labels describe the direction of the indicated commodity (coins go from buyer to seller). These are descriptive metrics and do not by themselves establish causes. Monitoring does not sample extra actions or alter world state. Headless/observer path regression-tested against standard simulation. GUI rendering requires pygame-ce and should be checked on the target machine.
