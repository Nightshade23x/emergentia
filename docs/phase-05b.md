# Phase 5B — Persistent orders and economic curriculum

Phase 5A remains unchanged. The new `emergentia.economy_b` entry point uses the same checkpoint schema and PPO reward, but adds a persistent market, diagnostics, configurable exploration, and three curriculum stages.

## Market

Each agent can have at most one one-unit outstanding order. A valid new order replaces its previous order. An order remains available for 12 clearing ticks by default, including its submission tick. Matching uses price priority, then submission time, then seeded random tie breaks; the price is the floored bid/ask midpoint. Orders are not escrowed: inventory and cash are revalidated before clearing, after consumption, and at death. Unmatched orders can expire or be replaced. The existing network observes market-wide best outstanding bids and asks, but not its own pending-order status explicitly. It is therefore partially observable. Starting reserves are new initial endowments, not gathered goods.

## Curriculum

- `warmup`: both goods can be gathered by any agent, two units of each good per agent at start.
- `bridge`: original specialisation restrictions, four units of each good per agent at start.
- `target`: original specialisation restrictions, zero starting goods.

All stages use the persistent market. PPO retains the survival and biological reward, food/fuel costs and waste penalties. No explicit reward for wealth or trade is added. Default entropy coefficient is 0.02 (Phase 5A: 0.01); default learning rate is 0.0003. Warm starts transfer weights only. Validate each stage before proceeding. Multiple changes are bundled here as a learning intervention; use a factorial comparison to isolate causal contributions later.

## Diagnostics

Training writes CSV and episode JSONL including order events, action counts by production role, cold deaths, and lifetime. Evaluation writes `raw.csv`, `summary.csv`, `diagnostics.jsonl`, and config. `matched_order_fraction` counts two filled orders per trade divided by valid submissions; replacements count as new submissions. Cold deaths are recorded by the original simulator's final cold-damage event; other deaths are not necessarily attributable to one cause. `--market legacy persistent` evaluates the same target checkpoint in both markets; `--ablate` also disables trading. Use disjoint development and final test seeds. The old and new market simulations do not have identical trajectories after different actions, and the curriculum changes multiple factors. One training run is insufficient for robust causal conclusions.

## Examples

```powershell
python -m emergentia.economy_b train --stage warmup --updates 150 --horizon 600 --warm-start runs/phase04/efficient/latest.pt --out runs/phase05b/warmup
python -m emergentia.economy_b evaluate --stage warmup --checkpoint warmup runs/phase05b/warmup/latest.pt --steps 600 --seeds 51000 51001 51002 51003 51004 --out runs/phase05b/warmup_validation
```

Only advance after inspecting validation results. No guarantee of learned economic survival is made. The short pilot used a different, older Phase 3 checkpoint and is not an evaluation of the user's Phase 4 model.
