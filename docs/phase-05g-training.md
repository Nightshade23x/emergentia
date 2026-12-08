# Phase 5G — adapting to economic mechanisms

This module trains the existing expanded Phase 5F network directly from a saved
`economy-order-v1` checkpoint. All agents are neural, with balanced assigned
production capabilities. The original model and its optimizer-independent weights
are preserved; a frozen copy supplies the reference KL penalty. No new reward,
observation features or market mechanics are introduced. The Phase 5E PPO update
is reused. The same mechanism-aware action mask is used for rollout sampling,
PPO log probabilities, reference KL and next-state value observations.

Example from the repository root:

```powershell
python -m emergentia.economy_g_train train --stage bridge --condition dedupe --agents 20 --horizon 1000 --rollout 128 --updates 100 --warm-start runs/phase05f/aware_best.pt --seed 24000 --lr 0.0001 --entropy 0.02 --beta 1 --gae-lambda 0.98 --out runs/phase05g/dedupe20
```

Compare all saved checkpoints against the unchanged Phase 5F policy using
`python -m emergentia.economy_g evaluate --conditions dedupe ...` on common fresh
seeds at 600 and 1000 ticks. Select on 1000-tick survival, with role-specific
survival, lifetime and productivity as secondary diagnostics. Validate the selected
checkpoint on another seed set with `--ablate` before advancing to target-stage
training. Checkpoints retain their Phase 5F schema; the economic condition is
metadata, not automatically applied by older evaluators. Always pass the intended
condition explicitly in the Phase 5G evaluator.

The `target` stage has zero starting food and wood, with assigned roles, unchanged
starting money and initial biological states. A separate frozen-policy evaluation
can measure sensitivity to removing reserves. This is not a claim that the agents
learned the market rule, or that results at a finite horizon establish indefinite
sustainability. Single training seeds and checkpoint selection require replication.

New outputs go into fresh directories; training writes configuration, training
CSV, per-episode JSONL and checkpoints. Existing runs remain untouched.
