# Phase 6H: episode-boundary geographical curriculum

Phase 6G showed substantial food/wood specialisation in regional maps but reduced survival. On selection seeds 78000–78009, the dispersed-trained candidate survived at 80.5% at 2,000 ticks; regional-trained candidates reached 64.5% and 65%. These are selection results, not independent validation. Trade effects on regional survival remain unknown.

## Design

Warm-start both arms from `runs/phase06g/dispersed_candidate.pt`. In the curriculum arm use strengths 0, 0.35, 0.65 and 1, each of the first three levels lasting three completed episodes. The final level lasts for the remaining training budget. The direct-regional arm uses strength 1 throughout. Each strength is the fraction of a deterministic sequence of tile swaps toward the exact Phase 6G regional permutation, not a fraction of Manhattan distance. Each world's seed controls the original map, target map and swap sequence. The resource tiles, stock, capacity, walkability, initial positions and world random streams are preserved. No map changes during an episode. Early extinction can accelerate stage transitions; log actual episode seeds and concentrations. Strength is not guaranteed to monotonically increase separation for every seed; report measured separation.

Both arms use 150 PPO updates, rollout 128, horizon 1000, 20 agents, seed 31000, learning rate 1e-4, entropy .02, reference KL beta 1 and GAE lambda .98. Neither rewards nor architecture change. Training logs report recent completed episodes in the current stage only (blank until one completes), plus actual concentration/separation. The `layout` config field is the base construction layout; `schedule` and `curriculum_levels` define actual training. Equal updates and world ticks do not guarantee equal agent-transition counts, because deaths differ.

## Commands (PowerShell from project root)

```powershell
python -m emergentia.geography_curriculum train --schedule curriculum --warm-start runs/phase06g/dispersed_candidate.pt --out runs/phase06h/curriculum20
python -m emergentia.geography_curriculum train --schedule regional --warm-start runs/phase06g/dispersed_candidate.pt --out runs/phase06h/direct20
python -m emergentia.geography evaluate `
    --case baseline runs/phase06g/dispersed_candidate.pt market `
    --case direct100 runs/phase06h/direct20/update-0100.pt market `
    --case direct150 runs/phase06h/direct20/latest.pt market `
    --case curriculum100 runs/phase06h/curriculum20/update-0100.pt market `
    --case curriculum150 runs/phase06h/curriculum20/latest.pt market `
    --layouts regional --horizons 1000 2000 --seeds (79000..79009) `
    --out runs/phase06h/curriculum_comparison
```

Compare equal-update arms, use 2,000-tick survival as primary selection metric, report specialists both per survivor and per initial agent, and retain all candidates. Independent evaluation on seeds 80000–80019 should compare selected candidate, equal-update direct control and frozen baseline, with `--ablate` to test all trade enabled versus all trade disabled. The ablation measures immediate dependence of a trained policy, not the best possible policy after retraining without trade. Existing personal vs market modes only distinguish stone/tool trading while retaining food/wood exchange. Avoid combining selected and independent results as independent evidence. One seed per training arm does not establish robust causal training effects.

## Validation

Tests cover exact endpoint maps, deterministic partial permutations, resource preservation, unchanged fixed-regional training, curriculum episode transitions, checkpoint compatibility, and trade on/off evaluation with accounting. `geography.py` now accepts optional `--ablate`; default evaluation behavior remains unchanged except the progress print includes the trade flag. Actual project checkpoints must be tested on the user's machine. No claim is made about improved survival prior to evaluation.
