# Phase 5C: Assisted multi-agent learning

Phase 5B bridge training failed to sustain a fully neural society. The benchmark survives, but the neural population increasingly submits purchase orders without supplying enough sell offers. This experiment provides scripted trading partners during learning without adding trade or wealth rewards.

## Implementation

`economy_c.py` extends the existing persistent-order world and PPO trainer. Each episode chooses a fixed, seeded, role-balanced cohort of neural agents; the remaining agents use the existing MarketBenchmark. Only neural actions and rewards enter PPO. Both groups act in the same world under identical economic and biological rules. No demonstration loss or scripted override is applied to learners. The previous network schema and reward function remain unchanged. Training resets when the last learner dies or the episode horizon is reached; evaluation continues to the horizon or total extinction.

## Experiment

Start with 4 neural and 16 scripted agents, two neural food producers and two neural wood producers. Use 600-tick bridge worlds and the validated Phase 5B warm-up checkpoint. Compare before and after training on development seeds, then confirm a selected model on fresh seeds before increasing the neural cohort. Use the same learner count for trade-on and trade-off comparisons. Fully neural evaluation (20 learners) contains no scripted assistance.

```powershell
python -m emergentia.economy_c train --learners 4 --updates 200 --horizon 600 --rollout 256 --warm-start runs/phase05b/warmup_best.pt --seed 18000 --out runs/phase05c/assisted04
python -m emergentia.economy_c evaluate --learners 4 --checkpoint selected runs/phase05c/assisted04/latest.pt --ablate --out runs/phase05c/evaluation04
```

The evaluator writes raw.csv, summary.csv, diagnostics.jsonl and config.json. Survival and lifetime are computed separately for neural and scripted groups; role-specific survival and neural purchases/sales are tracked. Trade categories (neural-neural, mixed, scripted-scripted) partition the transaction ledger. Neural purchase and sale counts can both include a single neural-neural transaction. Scripted survival is undefined when the entire population is neural.

A successful mixed society is not evidence that an unassisted neural economy is sustainable. Only subsequent fully neural evaluations can establish that. Warm-starting loads model weights, not optimizer state. Existing market observations still do not identify an agent's own outstanding order.
