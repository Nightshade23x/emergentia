# Phase 5G — Frozen-policy economic mechanism experiments

The Phase 5F validation left order replacement near 87% and 1,000-tick survival at 24.5% for the order-aware model. This phase tests mechanisms rather than changing learned weights. The original modules, checkpoint schemas and GUI remain unchanged.

## Factorial design

| Condition | Mask identical still-active order | Redistribute estate coins |
| --- | --- | --- |
| baseline | No | No |
| dedupe | Yes | No |
| recirculate | No | Yes |
| combined | Yes | Yes |

All agents are neural, in the same role-balanced bridge world with four units of each good per agent, 100 starting coins and 12-tick orders. Both the original economy-v1 and economy-order-v1 checkpoint schemas are accepted. For dedupe, only the exact existing side, good and price is excluded from the sampling distribution when the order is valid through the next clearing tick. Price, good or direction changes remain possible; renewal is allowed when an order would otherwise expire at the next clearing. The environment rejects a duplicate action if a caller bypasses the mask. No extra action, automatic gathering, free sale or price change is imposed. This is a rule intervention, not autonomous learned behaviour. Note that action masking can alter the choices of the original blind model without its explicitly observing a pending order.

For recirculation, after each full tick (including market clearing, consumption, death and order cleanup), the estate balance is distributed evenly to living agents. Integer remainder coins go to living IDs in sorted order rotated by current tick modulo living population. No currency is created or destroyed, no RNG is consumed for redistribution, and if all agents die the remaining estate is retained. The cumulative redistributed amount can exceed the initial money supply because coins can be redistributed more than once. The intervention cannot restore lost inventory or resurrect agents. The baseline uses the original sampling path and clearing logic.

## Evaluate

```powershell
python -m emergentia.economy_g evaluate `
    --stage bridge --agents 20 `
    --checkpoint long_gae runs/phase05e/long_gae_best.pt `
    --checkpoint aware runs/phase05f/aware_best.pt `
    --conditions baseline dedupe recirculate combined `
    --horizons 600 1000 `
    --seeds 65000 65001 65002 65003 65004 65005 65006 65007 65008 65009 65010 65011 65012 65013 65014 65015 65016 65017 65018 65019 `
    --out runs/phase05g/mechanism_comparison
```

This produces 160 trajectories with 320 endpoint observations. The same trajectory is sampled at both horizons, avoiding redundant simulation of the first 600 ticks. Extinct trajectories retain their final state for later horizons. The horizons are not independent replicates. `--ablate` additionally runs the trade-disabled versions (all conditions retain their recirculation setting, if any). Output must be a new or empty directory. All checkpoints are preloaded and hashed before output creation. Raw CSV and JSONL rows are flushed as each endpoint completes; summary CSV appears only after the full run. Config records checkpoint hashes, settings and torch version.

## Interpretation

Use matched seeds to compare each intervention against baseline *for the same policy and horizon*. Evaluate survival of both roles, mean lifetime, transactions per 100 living-agent ticks, gathering rates, consumed and lost inventory, resource stocks on the map, order replacement, exact redundant orders, zero-resource/zero-cash counts, cold deaths and currency in estates. Masked opportunities count agent decisions at which an exact pending order was disallowed, not counterfactual avoided attempts. Order replacements include legitimate price/resource/direction changes and may remain high after masking. A zero estate balance under recirculation is mechanically imposed while agents live, not proof of economic competence. Endpoints are paired by seed, but actions and RNG consumption may diverge following intervention. This experiment examines frozen policies under rule changes, not their ability to learn under the new rules. Select candidates before independent validation, and run trade-disabled checks before interpreting survival as economically dependent. Do not compare unequal horizons as independent evidence.

No reward or training change is included. Retraining and resource-rule interventions are deferred until after these results. The existing GUI is unchanged and does not expose these new mechanism settings yet.
