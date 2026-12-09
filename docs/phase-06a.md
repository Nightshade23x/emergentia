# Phase 6A — Unrestricted production baseline

The aim is to determine what happens when fixed food/wood gathering capabilities are removed, before adding skills or other new mechanisms. `emergentia.production evaluate` uses the final Phase 5 checkpoint without training.

## Controlled conditions

- `assigned`: exact Phase 5 target economy (fixed food and wood roles).
- `generalist`: every agent can gather either food or wood, with both capability flags true. Internal legacy cohort labels are unused for feasibility and excluded from published role statistics. Stone extraction remains disabled in both modes to avoid changing the goods set.
- Each mode can run with trade enabled and disabled using `--ablate`.
- Zero starting reserves, 100 coins per agent, dedupe, same map and population seeds, same architecture, reward, action vocabulary, initial placements and market rules. Policy weights remain frozen. No extra production bonus or skills.
- Because capability flags and action feasibility change, this tests the transfer of a fixed policy to a new environment; it does not establish the ceiling of a policy trained as a generalist.

## Run

```powershell
python -m emergentia.production evaluate `
    --checkpoint runs/phase05h/target_best.pt `
    --modes assigned generalist `
    --agents 20 `
    --horizons 600 1000 2000 `
    --seeds 69000 69001 69002 69003 69004 69005 69006 69007 69008 69009 69010 69011 69012 69013 69014 69015 69016 69017 69018 69019 `
    --ablate `
    --out runs/phase06a/frozen_comparison
```

80 trajectories, 240 world endpoint rows, 4800 per-agent endpoint rows. Raw and agent rows are saved incrementally; summary is written on completion. `config.json` records checkpoint SHA256, fixed market condition and classification parameters. `condition` in raw and agent CSV denotes production mode; `mode` in summary is the same. Role survival is intentionally blank in generalist rows. No output directory is overwritten.

## Measuring production behaviour

Each agent's successful food and wood harvests are counted, including harvests in its final living tick. The observed per-agent harvest totals are verified against actual simulation gather results. `agents.csv` retains lifetime production, buys, sales, lived ticks, survival and (only in assigned condition) assigned role, for every initial agent. Descriptive classes:

- insufficient: fewer than ten successful food/wood harvests combined;
- food-focused or wood-focused: at least 80% of harvests of the relevant resource, at least ten harvests;
- mixed: otherwise.

These thresholds are diagnostic conventions, not restrictions, traits, or rewards. Focused fractions exclude insufficient-production agents and are computed both for all initial agents and for survivors only. Keep the denominator and class counts visible; survivor-only results can hide selection effects. Output concentration is not proof of durable specialisation: geography, short lifetimes, or inherited policy biases can cause it. Later analysis should examine persistence across time windows, spatial opportunities and trade patterns, sensitivity to thresholds, and compare learned generalists with and without skill bonuses. No skills, tool manufacturing, or new training are implemented here.

## Checks

Regression test matches Phase 5 assigned actions, results, metrics, ledger and agent/market states. Tests cover two-good feasibility, exclusion of stone, harvest on death tick, classification boundaries, and snapshot accounting. A CLI smoke run with an older transferred pilot checkpoint validates output structure; it does not measure final trained policy performance.
