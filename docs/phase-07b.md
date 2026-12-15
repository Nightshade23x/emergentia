# Phase 7B — Voluntary resource gifts

## Hypothesis

Agents may learn to transfer food or wood to a nearby individual without payment, if the indirect consequences help their own survival. A gift is an observable transfer, not by itself evidence of altruism, intent, reciprocity, or trust.

## Mechanism

Eight directional actions append to the existing 34 actions: one food or wood unit to a cardinally adjacent agent. Eligibility requires the donor to hold the resource and an adjacent recipient at the start of the tick. The recipient need not consent. The action occupies the donor's tick (underlying WAIT, no rest gain). All eligibility and recipient condition records use the pre-action snapshot; debits precede credits, then the existing market clears and ordinary actions execute. Receiving a resource does not enable another gift until the next tick. Pending orders are revalidated by existing clearing rules. Gifts do not move currency or alter tool provenance. The original conservation checks still apply. The underlying action-count logs record the donor as waiting; the separate gift ledger is the authoritative gift record. To preserve Phase 7A input compatibility, the previous action of a gifting agent is encoded as `unknown`, not a new social signal.

The 60 social input features stay unchanged. New actor rows have zero weights and bias -3. The other actor rows, encoder and critic are copied. The reward and anchored PPO update are unchanged; no group reward, gift bonus, prescribed generosity or identity-specific memory is introduced. `control` masks all eight gift actions, `gifts` enables feasible ones. Both learn from the same social observations.

## Experimental protocol

Warm start both arms from the Phase 6H regional candidate; train 100 updates with the same seed and hyperparameters. Compare the frozen policy with gifts on/off, both matched trained policies with gifts on/off, on fresh regional seeds. This is an exploratory test; later replication across training seeds is needed for general claims. Use identical checkpoints for within-policy gift ablation. A gift rate above zero can result from stochastic exploration alone; compare frozen and matched trained policies rather than declaring cooperation from counts.

## Outputs

`training.csv`, `episodes.jsonl`, checkpoint files and config (including warm-start hash). Evaluation produces `summary.csv`, `raw.csv`, `agents.csv` and `gifts.csv`. The last is one row per successful gift at the maximum requested horizon, with seed, tick, donor, recipient, resource, donor and recipient pre-action stock and need flag. Food need is hunger >=60; wood need is warmth <=30. These diagnostic thresholds affect neither eligibility nor reward. The gift rate uses living-agent ticks with at least one feasible gift as denominator (zero when gifting is disabled). Reciprocal gift pairs are unordered pairs with observed gifts in both directions, not proof of contingent repayment. All endpoint counts are cumulative.

Tests cover actual food transfer and consumption, pre-action feasibility and reciprocal exchange, pending-order invalidation, no-gift regression and checkpoint roundtrip, and training/evaluation integration. Actual user checkpoints must be tested on the user's machine.
