# Phase 6E.1 — Personal tool manufacturing

A staged pilot, not a fully developed industrial market. Existing modules and checkpoints remain unchanged. The new environment retains unrestricted food/wood production, experience-based bonuses, persistent food/wood orders, deduplication, 100 coins per agent and zero resource reserves. The optional `tools` intervention enables finite stone extraction and personal crafting. `control` disables both, retaining Phase 6C skill productivity. No stone/tool trade yet; this isolates feasibility of making and using a tool before introducing new market goods.

## Mechanics

- Stone: already present on the map; one unit per successful gather, no regrowth or productivity bonus.
- Crafting: 2 wood + 1 stone creates a single personal tool with 20 uses. One tool maximum, no replacement until worn out. Crafting occupies a tick (mapped to WAIT in legacy action counters), no separate energy cost or rest benefit. Pending food/wood trades clear first, then crafting requirements are revalidated. Failed crafting consumes no materials.
- Tool: one additional unit of food/wood per successful harvest if remaining tile stock permits, after the experience bonus. Every successful food/wood harvest with an active tool uses one charge, even if the tile has no spare stock. Durability is lost at death; tools cannot be transferred in this pilot.
- Accounting: food, wood, stone, tools, durability and money balances checked at evaluation endpoints. Wood and stone consumed in crafting are tracked. `food_bonus` and `wood_bonus` include both experience and tool yield; subtract the separately recorded `food_tool_bonus` and `wood_tool_bonus` to obtain experience-only bonus.
- Existing inventory and local map observations already include stone. Append one observation (remaining tool durability / 20) and one action (craft_tool). The new input column is zero, old weights copied, new craft actor row zero with bias -2 as an initial exploration choice. Mask unavailable crafts and stone gathering in control. Existing action logits match to floating-point tolerance for equivalent control observations; expanding the categorical action space may alter sampled trajectories even under equal seeds.
- No direct tool, mining, trading or specialisation reward; same survival potential, PPO and fixed-reference KL. New crafting action is initially untrained. Sparse delayed benefits and KL anchoring may inhibit crafting. The pilot measures adoption rather than assumes it.
- Agent CSV includes lifetime stone extraction, crafting counts, tool uses, losses, bonus units, and exact food/wood harvest counts per complete 200-tick window (JSON array of `[food,wood]` pairs). Stone and crafting are not included in legacy food/wood specialisation categories.

## Suggested pilot

Run `python -m emergentia.manufacturing train --agents 20 --mode tools --warm-start runs/phase06c/skills_best.pt --seed 28000 --updates 100 --horizon 1000 --rollout 128 --lr 0.0001 --entropy 0.02 --beta 1 --gae-lambda 0.98 --out runs/phase06e/tools20`. Compare frozen checkpoint in control and tools environments with trained updates 25, 50, 75 and 100 in tools mode at 1000 and 2000 ticks using 10 fresh seeds (73000–73009). The expanded frozen model is not a learned crafting policy; the initialized craft action allows exploration when feasible. No matched additional-training control or held-out manufacturing validation yet. Choose next steps based on actual adoption, benefit, survival, resource accounting and individual behavior, not survival alone.

## Verification

98 tests passed in reconstructed source tree matching the Phase 6D locator. Tests include recipe, depletion, wear, death accounting, revalidation after pending sale, identical controlled action-sequence regression, network expansion and end-to-end train/evaluate. A separate five-update smoke test and 12 short trajectories (24 endpoints) using an older converted pilot checkpoint completed. Actual selected skill checkpoint not available in the test environment. Test fixture positions and tile quantities are deliberately controlled; fixture tests are not evidence of learned crafting.
