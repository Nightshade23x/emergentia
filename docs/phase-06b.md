# Phase 6B — Trained generalist control

Phase 6A showed that the frozen Phase 5 final policy can survive without assigned professions. Phase 6B adapts it to this environment with unchanged PPO, GAE, reward, action vocabulary, network architecture, dedupe and KL reference regularisation. `GeneralistTrainer` inherits rollout and update logic from `MechanismTrainer`; only world creation changes to `ProductionWorld(..., 'generalist', ..., True)`. Zero initial reserves, food and wood gathering permitted for everyone, stone disabled, no skill bonuses, 100 starting coins per agent. All agents use a shared neural policy with independently sampled actions. No scripted agents.

## Train

```powershell
python -m emergentia.production_train train `
    --agents 20 --updates 100 --horizon 1000 --rollout 128 `
    --warm-start runs/phase05h/target_best.pt `
    --lr 0.0001 --entropy 0.02 --seed 26000 --beta 1 --gae-lambda 0.98 `
    --out runs/phase06b/generalist20
```

The existing economy-order-v1 schema is preserved. Training logs omit misleading internal assigned-role survival fields. The recent training averages are over up to ten completed worlds, not independent evaluation. New world seeds advance by episode. Output directories must be empty; prior checkpoints and code are untouched.

## Compare checkpoints on new worlds

```powershell
python -m emergentia.production_train evaluate `
    --agents 20 --modes generalist `
    --checkpoint frozen runs/phase05h/target_best.pt `
    --checkpoint trained025 runs/phase06b/generalist20/update-0025.pt `
    --checkpoint trained050 runs/phase06b/generalist20/update-0050.pt `
    --checkpoint trained075 runs/phase06b/generalist20/update-0075.pt `
    --checkpoint trained100 runs/phase06b/generalist20/latest.pt `
    --horizons 600 1000 2000 --seeds (70000..70019) `
    --out runs/phase06b/generalist_comparison
```

100 trajectories and 300 endpoint observations. Each checkpoint uses the same evaluation seeds and conditions. `--ablate` additionally evaluates trade disabled. `--modes assigned generalist` additionally evaluates the assigned-role control. Each checkpoint is loaded and hashed before output creation. The evaluator reuses Phase 6A world and summary logic, retains policy labels, writes raw and agent rows incrementally, and does not report unused internal cohort labels as actual professions. Selection should consider 2000-tick survival, trade and per-agent production; retain frozen policy if it performs best. A separate seed set is needed for independent validation. Trade ablations are fixed-policy interventions, not individually optimised policies for each market condition.

## Next

Phase 6C will add resource-specific experience and a bounded productivity mechanism. It must compare against an architecture- and training-matched no-bonus control, preserve accounting, and examine output concentration and persistence across time windows instead of treating lifetime harvest shares as proof of professions. No production skill mechanism is implemented in Phase 6B.
