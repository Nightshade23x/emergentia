# Phase 5D: Fixed-reference PPO regularisation

Phase 5C's direct transition from 4 to 16 neural learners degraded survival and selling. Phase 5D tests whether regularising the learned policy against the selected Phase 5C checkpoint limits destructive drift. It does not change the world, reward, action mask, policy architecture, observations, or scripted agents. The reference is a frozen copy of the warm-start weights and is never updated. PPO minimises its original loss plus beta times the mean KL(reference || current policy) evaluated on current rollout observations, using the same feasibility mask. Beta=0 reproduces the previous PPO update. This is a soft penalty, not a hard bound on policy changes. It may preserve undesirable behaviours as well as useful ones.

## Controlled experiment

Use `assisted04_best.pt` as the reference and starting weights. Keep the 16 learners, seed 20000, 600-tick horizon, 128-tick rollout, learning rate 0.0001 and entropy 0.02 from the previous assisted16 experiment. First test beta=1 for 100 updates and compare to the original unregularised run at matching update counts. Evaluate both on the same development seeds, 58000–58009, at 16 and 20 learners. Reserve new seeds for confirmation of a selected policy. The historical control is valid if the checkpoint and implementation have not changed. For a fresh control, the new trainer also accepts `--beta 0`.

```powershell
python -m emergentia.economy_d train --stage bridge --learners 16 --updates 100 --horizon 600 --rollout 128 --warm-start runs/phase05c/assisted04_best.pt --lr 0.0001 --entropy 0.02 --seed 20000 --beta 1 --out runs/phase05d/anchored16
```

Checkpoints remain `economy-v1` and are evaluated using `python -m emergentia.economy_c evaluate`. The config stores the full reference SHA256; the training log includes mean post-update reference KL over rollout observations, survival for both populations, population-wide survival, neural-to-scripted sales and estate coins. The last two are derived from existing metrics, not additional reward terms. Episode metrics are recorded before the corresponding PPO update, so use fixed-checkpoint evaluation for selection.

Compare survival by role and cohort, total survival, lifetime, and direction of trades. A small KL alone does not establish a good policy. No improvement is guaranteed, and even an unchanged reference fails to sustain scripted agents at 16 learners. If the experiment only preserves the reference or fails, consider a smaller population transition (12, 14, 16 learners) or a separate observation/reward experiment. Do not select on held-out confirmation seeds.

## Verification

The unit tests cover masked KL, exact zero-beta PPO equivalence in a small deterministic regression, frozen reference parameters, finite updates, and existing checkpoint compatibility. A five-update smoke test and eight short evaluation worlds were run with a transferred older pilot checkpoint; these do not demonstrate long-horizon learning performance.
