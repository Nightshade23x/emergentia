# Phase 7E — Emerging associations and cooperative groups

## Research question

Do agents with the existing social perception, gifting, private contact/gift/trade history, conflict and hostility history establish persistent relationships or cooperative groups? Do those patterns occur more often than expected from the feasible gift-recipient choices in the realized trajectories?

This phase is deliberately **observational**. No group labels, memberships, rewards, mechanics, explicit group actions, policy inputs or checkpoint parameters are added. Agents still choose individual actions. No further PPO training or checkpoint sweep is required. `AllianceWorld` extends the existing Phase 7D world only to record data. Contact is the existing pre-action radius-two Chebyshev rule; gifts retain their existing cardinal adjacency rule.

## Two distinct graph layers

Use 200-tick complete windows. A pair of agents may form different kinds of ties:

- **Spatial association:** at least 20% of jointly lived ticks in contact in a window, with both alive for at least half the window. A persistent association requires qualification in at least two consecutive complete windows. This expresses co-location, not friendship or alliance. Geography can create these patterns without any social preference.
- **Reciprocal gift:** at least one gift in each direction during the horizon. A simultaneous exchange counts as reciprocal but not a return gift; returns require previous receipt before the current tick.
- **Persistent peaceful support:** both directions of gifting in complete windows, gifts spanning at least two distinct complete windows, and no attempted hostility in either direction during complete windows. Even a blocked theft or strike disqualifies that pair. The incomplete trailing window is excluded from persistence calculations. This is a conservative proxy for cooperative ties, not proof of an intentional alliance.

For each persistent network report connected components (minimum two members), with components of at least three agents counted as candidate groups. Connectivity does not imply that every pair in a group cooperates or that members coordinate. Report historical components and components restricted to surviving agents separately, to avoid confusing past relationships with surviving groups. For spatial stability, report Jaccard similarity between adjacent full-window association edge sets, excluding comparisons with both sets empty. No post-hoc threshold tuning.

## Conditional recipient null

For every completed gift, record its actual donor, tick, good, need flag, and all legal adjacent recipients of that good with the same pre-action need flag. Include the realized recipient. Count gifts with more than one such alternative as informative choices. A donor obliged by physics to give to the only eligible recipient provides no discrimination evidence.

Simulate 199 recipient-randomization replicates for each world/horizon. Each observed gift is redirected uniformly over its recorded alternatives, holding donor, tick, good, need, realized contact conditions and all actual hostile events fixed. Compare repeat gifts, return gifts, reciprocal pairs, persistent peaceful support ties, and historical/living support groups. At the summary level add replicate counts over worlds before calculating null means and empirical upper-tail fractions with a plus-one correction. These fractions are descriptive, not formal significance tests: actual recipient choices can change subsequent inventories, movement, survival and feasible alternatives; the null does not re-simulate those dynamics. If all alternatives are singletons or groups are absent, do not claim preference or emergent alliance.

Trades are separately measured but not used to define support, because a global market can match any eligible counterpart without deliberate partner selection.

## Frozen comparison

Use one Phase 7D trained checkpoint in all arms, same fresh evaluation seeds and horizons:

- `full`: all memories and conflict actions enabled.
- `hostile_blind`: Phase 7C memory retained, Phase 7D hostility history zeroed; all hostile actions still legal.
- `all_blind`: all history inputs zeroed, while current nearby agent observations and inventories remain visible. All hostile actions remain legal.
- `peaceful`: all existing history inputs retained, hostile actions and guard masked.

These are inference-time ablations of one policy, not independently trained policies. Each changes the trajectory and may create distribution shift. Checkpoint identities are SHA-256 recorded. Suggested seeds 85000–85009, 20 agents, regional geography, 1000/2000 ticks, 199 null draws, no training. Null replicates are conditional resampling, not additional independent worlds; the ten environments are still exploratory.

## Output

- `summary.csv`: grouped survival, trade, gifts, informative choices, hostility, support, association, and null comparisons.
- `raw.csv`: per-world/horizon Phase 7D accounting and additional graph diagnostics.
- `pairs.csv`: lifetime contact, trade, hostility and directed gifts, qualifying window counts, persistent ties.
- `groups.csv`: components and exact member IDs by network/horizon (IDs only internal to each world).
- `windows.csv`: temporal association network summaries.
- `null_draws.csv`: per-world/horizon replicate counts.
- `gift_choices.csv`: actual gifts and need-matched alternative recipients, emitted once per trajectory at the largest horizon.
- `config.json`: all arguments, definitions and SHA-256 checkpoints.

All earlier world and conservation assertions remain active. New checks reconcile cumulative contact-window counts, gift-choice records, reciprocal gifts, repeated gift edges and prior-giver returns with existing Phase 7D diagnostics. Pure analysis and simulator-only regression checks were run in development; the workspace had no installed PyTorch, so the real checkpoint and export smoke tests must be run in the project's virtual environment.

Run `python -m emergentia.alliances --help` for CLI and `python -m pytest -q` for tests.
