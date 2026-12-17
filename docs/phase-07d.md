# Phase 7D — Local competition and conflict

**Question.** When a society of neural agents can already survive, trade, craft, share and remember individuals, will hostile alternatives emerge without any explicit reward for attacking? Does private hostility history affect later actions?

## Intervention

This phase adds two modules, `conflict_rules.py` and `conflict.py`. Earlier modules and checkpoints are unchanged. Retain the 42 Phase 7C actions and append 13 actions: eight directional one-unit food/wood theft choices, four directional strikes, and one guard choice. No weapons, groups, imposed enemies or reputation.

- Hostile actions require a cardinally adjacent, living target at the beginning of the tick. Theft requires a positive initial stock of the selected good; strikes require target health above 1.
- Guard is available when at least one other agent is cardinally adjacent. One guard action blocks all incoming thefts and strikes in that tick. Every interaction occupies one action; it replaces movement, rest, harvesting, consumption or order submission.
- Resolve using original positions, original inventory and health, simultaneous choices, and original history. A voluntary gift declared by its owner reserves its original unit ahead of theft. Theft transfers one existing good without payment; multiple thieves compete for remaining original units. Newly acquired food/wood cannot finance any outgoing transfer during that tick. Ties use a dedicated seeded per-tick RNG, independent of market and production RNG.
- Strike removes up to five health points, capped so direct health loss cannot reduce an agent below one. More than one simultaneous strike can exhaust this budget. Ordinary starvation, exhaustion and cold rules still apply. The experiment records damage and same-tick deaths following successful hostility, not an asserted causal count of killings.
- Gifts resolve first, hostile transfers and damage second, then market clearing, production, movement and survival. A stolen unit may invalidate a pending sale. Currency, inventory, resource and tool accounting stay unchanged.
- The policy sees five new features per existing visible-neighbor slot: hostile attempts received from that individual and made against them; successful hostility in both directions; recency of last received hostile attempt. Counts use n/(n+2), recency uses 1/(1+elapsed/100). No numeric identity is supplied to the network. The memory is private, not shared. The prior-contact, gift and trade memories of Phase 7C remain available in all arms.
- No additional reward/penalty for stealing, striking, guarding, forgiving or retaliating. The existing individual survival potential, waste penalties and PPO/KL settings are unchanged. The new input weights are zero, old output rows are copied, and new action rows start with zero weights and bias -3. (The prior -3 convention gives new choices a small but nonzero probability; enabled actions change the sampling distribution.)

## Conditions and experiment

- `control`: all new actions masked; only the original memory and gift mechanics operate.
- `blind`: new actions available, new private hostility inputs all zero. Phase 7C inputs remain available.
- `conflict`: new actions and private hostility inputs enabled.

Start one conflict-enabled training run from the committed Phase 7C memory candidate. Use seed 34000, 20 agents, 1000-tick regional worlds, 100 updates and rollout 128 with the previous learning rate, entropy, GAE and KL hyperparameters. No checkpoint sweep; use the last checkpoint. Evaluate five paired cases (frozen control, frozen conflict, trained control, trained blind, trained conflict) on seeds 84000–84004 at 1000 and 2000 ticks. Five worlds and one training seed are exploratory. Differences between frozen and trained checkpoints include general continued training; without a separately trained control arm they cannot establish a learning effect due solely to hostile choices. Same-policy ablations isolate action availability or hostile observation visibility more directly, but trajectories can diverge.

## Outputs and interpretation

Training logs recent conflict counts, opportunity counts and individual survival. Evaluation writes `summary.csv`, per-world `raw.csv`, `agents.csv`, `pairs.csv`, `conflicts.csv`, `gifts.csv`, and `config.json` with SHA-256 checkpoint identities. The events files record each event once, at the maximum requested horizon. Agent and pair rows are cumulative at each horizon.

Opportunity denominators count each legal actor-resource-direction or strike-direction choice before actions are selected; guarding counts one legal choice per adjacent agent-tick. Compare attempted thefts/strikes, their success fractions, guard rates, blocked attempts, units transferred, damage, survival, gift rates and market trades. Compare attempts against prior attackers per matching action opportunity to attempts against other targets per opportunity; simultaneous attempts do not count as prior hostility. Zero denominators are blank in summary CSV. High rates do not establish intent, justified retaliation, altruism or causal effects on individual survival. A target with a prior hostile interaction is defined by a previous attempted attack, including a blocked attempt.

All existing accounting checks execute at episode boundaries/evaluation horizons. New tests include contention, guard, gift priority, legacy regression, pending order invalidation, private memory, checkpoint transfer and neural training/evaluation exports.

Run `python -m emergentia.conflict --help` and `python -m pytest -q`. This development workspace lacked PyTorch; pure resolver tests and world-only tests executed, but real neural smoke tests and checkpoint loading must be verified in the project virtual environment.
