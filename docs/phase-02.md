# Phase 2 — Survival laboratory

Every tick, hunger rises by one and age increments. Movement attempts cost two energy; gathering attempts cost three (even if blocked or empty). Rest restores six energy. Eating consumes one food and reduces hunger by 30 after the per-tick increment. Waiting does not restore energy. All biological values are capped at 0–100. At maximum hunger, health loses four points per tick; at zero energy, it loses two more. Health recovers one point when hunger is at most 30 and energy at least 50 and there is no damage. Death occurs at zero health, and inventory is removed and tracked in `lost_inventory`. There are no births, water needs, trades or neural policies yet.

Turn order: resolve movement, gather, update metabolism and remove dead agents, then regenerate food. Failed actions still incur their activity costs. These parameters are design choices, not calibrated biological measurements.

The random policy samples all actions uniformly. The rule-based survival benchmark eats when hungry, rests when tired, gathers food and searches for reachable food within six steps, avoiding occupied tiles. It has no learned parameters and uses local information. The two policies receive the same seeded world and starting positions. This benchmark is not necessarily optimal and can camp on renewable food tiles.

Resource accounting: initial resources + regeneration = remaining world stock + live inventory + consumed food + lost inventory (as applicable). Survival fraction is survivors divided by initial population. Mean lifetime so far counts each living agent's current age and each dead agent's age at death; it is a horizon-limited measure, not estimated life expectancy.

Run `python scripts/compare_survival.py` for paired-seed results at 500 ticks. Five seeds are a smoke test, not a statistically conclusive evaluation. Preserve separate unseen seeds for future neural model evaluation.

Use `--no-survival` with the random policy for Phase 1 compatibility. The original seed-42 200-tick resource totals are preserved in that mode.
