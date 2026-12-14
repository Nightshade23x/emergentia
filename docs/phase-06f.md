# Phase 6F — Four-good market

## Intervention

Personal manufacture from Phase 6E is retained. `personal` enables only
food/wood trading; `market` also enables stone (prices 1,2,4) and tools
(prices 2,4,8). Both modes have unrestricted production, the same recipe
(2 wood + 1 stone), 20 food/wood harvest charges per tool, one tool per
agent, and the same survival rewards and experience bonuses. Market orders
are one unit, persistent for 12 ticks by default, with duplicate suppression,
price/time priority and midpoint pricing. Clearing precedes crafting and
harvesting. Tools can be sold used; the exact remaining charges, original
maker and world-local serial transfer without repair. A buyer must own no
tool. Outstanding orders are revalidated when a tool breaks, is crafted,
or its owner dies. Buyers observe the mean durability of tools at the
best ask, not individual offers; offers are not quality-specific.

## Neural transfer and control

The existing manufacturing action indices and pretrained layers are retained.
Nine observation features cover stone/tool market quotes, pending good flags,
and best-ask tool durability; their weights start at zero. Twelve order
actions are appended with zero weights and bias -3. Both modes use the same
41,507-parameter architecture; new actions are masked in personal mode.
The reward is unchanged. The bias and prices are experimental choices,
not optimal parameters. Frozen expanded models may trade through stochastic
exploration, so compare against them before attributing trade to learning.

## Evaluation and diagnostics

`raw.csv` contains cumulative endpoint totals; `agents.csv` retains individual
production, buying, selling and external tool-use counts, including the
Phase 6E window harvest counts. `tool_transfers.csv` records each tool transfer
once at the longest horizon, with world-local maker/serial, remaining charges,
price and parties. `unique_tools_traded` distinguishes individual tools from
repeat transfers. `external_tool_uses` counts harvests by non-original-makers;
`external_tool_bonus` counts actual extra units from those harvests. Stone
purchases used for crafting are attributed purchased-first, with purchased
stock reduced on resale; this is an accounting convention for fungible stone,
not a claim about physical identity or the agent's intentions. Transferred
charges are a cumulative flow and can count the same charges more than once.
The evaluator checks legacy material, tool, currency and durability balances,
and new trade and use accounting at every endpoint. No evidence of learned
specialisation follows from trade counts alone.

## Commands

Train using `python -m emergentia.four_goods train --mode market --warm-start
runs/phase06e/tools_best.pt --seed 29000 --out runs/phase06f/market20`.
For a matched additional-training control use `--mode personal` and a distinct
output directory with all other arguments unchanged. Evaluate with repeated
`--case LABEL CHECKPOINT MODE` and fresh seeds, e.g. 75000–75009 for selection.
Use independent seeds for the subsequent validation. `--ablate` disables
all trading in the additional conditions, not just stone and tools.

## Verification

Reconstructed the 42 source/test files in the December 14 locator (all
matched the prior patches). Extracted the manufacturing production-only
helper without changing Phase 6E's clearing order. All 104 tests passed in
the container, including 6 new tests. The 5-update smoke test and 12 short
trajectories (24 endpoints) used an older transferred pilot checkpoint,
not the user's manufacturing policy. No new-good trades occurred in that
short smoke run; deterministic tests verify stone purchase, crafting from
purchased stone, used-tool sale/resale, external use, death and expiry.
