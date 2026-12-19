# Phase 7F — Long-horizon resilience under resource shocks

Phase 7E found persistent spatial associations but no support groups of at least
three agents; recipient-choice null comparisons did not establish preferential
cooperation. This phase tests whether the existing society persists under an
external environmental disturbance, rather than training more policies or
assuming alliances exist.

## Experimental design

Freeze the Phase 7D conflict candidate. Use regional geography, 20 agents,
trade and all Phase 7D actions enabled. Compare full social/hostility memory
with the same checkpoint under the Phase 7E all-blind inference-time ablation
(which retains current perception and contact features that are not hidden by
that ablation). No new reward, training, births, group mechanics or observations.

For each seed and memory condition, simulate a common prefix through tick 2000.
Copy the entire world and seeded action sampler into four branches:

* Control: no disturbance.
* Food: reduce every food tile's current stock to floor(20% of its stock).
* Wood: apply the same reduction to wood tiles.
* Combined: both reductions.

The integer floor can remove more than 80% of a small tile's stock; actual
removed quantities are reported. Suppress targeted regrowth for the next 500
completed steps (2001–2500 inclusive), then restore the original regrowth
intervals. Inventory, money, world geometry, tile capacities, tool durability
and agent parameters are unchanged. Stone is untouched. Worlds already extinct
at onset receive no intervention and remain in the intention-to-treat summary.
No random numbers are consumed by the shock itself. After branching, different
actions and population sizes may change random-number consumption; this is a
paired prefix, not a guarantee of identical post-shock randomness.

Suggested exploratory run: five fresh seeds 86000–86004, horizon 5000.
An independent rerun may request horizons 5000 and 10000 (same trajectories,
no additional training). No claims of statistical significance from five worlds.

## Measurements

* Survival, mean lifetime, matched control gaps per seed, cumulative resource
  flows, circulating/dead estate coins, gifts, hostility and tools.
* Per-living-agent stock, health, hunger, warmth and cash Gini in the trajectory.
  Undefined quantities are blank, not zero.
* Pre (1500–2000), shock (2000–2500), early recovery (2500–3000) and long recovery
  (3000–horizon) windows. Cumulative counter differences use endpoints and are
  normalised per 100 living agent-ticks; rate ratios use the pooled matched
  control rate. Undefined ratios are blank. Windows ending at different
  horizons overlap and must not be added.
* Population retention uses the population at the window start. Deaths are
  permanent, so recovery refers to restoration of resource/economic function,
  not population rebound. Survivor-only measurements are subject to selection.
  Compare surviving population alongside rates and control gaps.
* At every recorded time, initial world stock + regrowth equals current stock
  + harvested stock + experimentally removed stock. Targeted regrowth must be
  zero during suppression. Existing Phase 7D invariants are checked at each
  requested horizon.

The onset snapshot is immediately before depletion. The shock window includes
the depletion event and the subsequent 500 steps. If extinction occurs,
scheduled observations retain the final actual tick and zero population.

## Outputs

* summary.csv: per-mode, disturbance and horizon pooled counts, survival,
  matched survival gaps, mean lifetime and flow rates.
* paired.csv: individual seed's matched survival and lifetime differences.
* raw.csv: individual endpoint snapshots.
* timeline.csv: scheduled snapshots every 250 ticks plus all exact boundaries.
* periods.csv: per-world phase rates and retention.
* recovery.csv: pooled phase rates, control-relative rates and retention.
* config.json: arguments, checkpoint SHA-256 and PyTorch version.

CSV files are refreshed after each complete mode/seed block. Interrupted runs
may contain only completed blocks; check the world counts and terminal output.
Use a new empty output directory for each run.

## Verification

Five simulator-only tests passed in the development workspace with import-only
PyTorch stubs; these tests exercise real world dynamics, matched prefixes,
depletion, restoration, conservation, extinction and aggregation. A real
checkpoint/export smoke test is included but requires the project's PyTorch
environment. Run the full test suite locally before the research evaluation.
