# Phase 6G.1 — Regional resource concentration diagnostic

## Phase 6F closeout

Selection seeds 75000–75009: market update 50 achieved 200/200 survival at tick 2000, 71 stone trades, 21 tool trades, 209 external tool uses and 187 external bonus units. Of 200 initial agents, 19 used another maker's tool, four did so without crafting a tool themselves, and one crafted using purchased-attributed stone without mining. Of 200 survivors, 3 met the persistent food/wood specialisation definition with 10 harvests per window; 12 did so with 5 or 3. This is exploratory and selection-conditioned.

Independent seeds 76000–76019: selected market achieved 396/400 survival, 105 stone trades, 31 tool trades (30 unique tools), 307 external tool uses, 258 external bonus units, and 66 purchased-stone-attributed crafts. Frozen market had 398/400 survival, 68 stone trades, 30 tool trades, 272 external uses. Additional-training personal control evaluated in market mode had 399/400 survival, 86 stone trades, 28 tool trades and 245 external uses. The control was update 100, versus selected market update 50; this does not isolate a training-condition effect at equal training budget. The uploaded individual records and tool transfers were from selection seeds, not independent seeds. No widespread specialisation or superior survival established. Purchased stone is tracked by purchased-first attribution, not individual stone serial numbers.

## Design

A new `geography` evaluator imports the four-good policy, production system and market without changing them. Dispersed layout is exactly the original world. Regional layout permutes only resource-bearing tiles: sort resource positions by a randomly chosen coordinate axis with additive uniform jitter spanning 35% of that axis's extent; assign contiguous groups of randomly ordered resource types to these ranked positions. Both axis and order are selected by a dedicated RNG seeded from the world seed. Water, empty cells, spawn positions, resource-bearing positions, tile counts, initial stock, capacities and regrowth rules remain identical within seed. The new layout is never applied after a run starts. No assigned roles, new observations, rewards or price changes. The policies stay frozen. This is a distribution-shift diagnostic, not an experiment in trained geographic adaptation.

Each raw endpoint records initial symmetric mean nearest food-to-wood and wood-to-food Manhattan distance (not traversable path distance). Summary averages this across worlds, and pools count metrics. Records include exact agent windows, 3/5/10 minimum harvest eligibility and specialist counts among survivors using >=80% of actions in the same food/wood good for each of the latest three complete 200-tick windows. These are food/wood measures, not all-profession classification. External users with no crafts and purchased-stone crafters with no mining are lifetime behaviour counts. Tool transfers are written at the final horizon only. Accounting checks include food, wood, stone, tools, durability, money, trade volumes, external uses, and finite world stone stock. Summary is produced only at completion. Existing nonempty output directories are rejected; no automatic resume.

## Run

Use both update-50 checkpoints (market_best and personal20/update-0050) in both personal and market modes, both layouts, seeds 77000–77009. Food/wood exchange remains enabled even in personal mode. Compare market versus personal within each checkpoint and layout, and compare the two checkpoints at the same update count. Selection of market update 50 was based on earlier results, so a replicated, prespecified multi-seed experiment is still needed for stronger causal claims. Eight conditions x ten worlds = 80 trajectories; two nested horizons = 160 world endpoint rows, 3200 agent endpoint rows at population 20. The matched checkpoint and new world seed set address the previous update-count mismatch but not training-seed uncertainty.

```powershell
python -m emergentia.geography evaluate `
    --agents 20 `
    --case control_personal runs/phase06f/personal20/update-0050.pt personal `
    --case control_market runs/phase06f/personal20/update-0050.pt market `
    --case trained_personal runs/phase06f/market_best.pt personal `
    --case trained_market runs/phase06f/market_best.pt market `
    --layouts dispersed regional `
    --horizons 1000 2000 `
    --seeds (77000..77009) `
    --out runs/phase06g/geography_pilot
```

Inspect whether regional geography increases actual productive exchange, reduces gathering labour per live tick, or causes survival degradation. No guaranteed trade advantage or specialisation. If regional policies fail, train matched policies in the new environment rather than interpreting out-of-distribution failure as an equilibrium result. No changes to previous modules.
