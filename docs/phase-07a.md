# Phase 7A — Local social perception

## Research objective

Phase 6 established productive exchange, manufacture, and geographical specialisation. On independent regional seeds 80000–80009 at 2,000 ticks, the Phase 6H curriculum policy survived at 81% with trade and 12% without, versus baseline 71%/13.5% and direct 72%/8%. These are frozen-policy trade ablations, not a demonstration that a policy trained without trade cannot survive. Each training approach used one training seed.

Phase 7A introduces a local observation interface and encounter-network diagnostics, without changing simulation dynamics or training a new policy. The next social interaction experiment can use this interface to target local neighbours. Stable agent IDs are used for diagnostics, not given to the neural network as arbitrary numerical features. The policy cannot yet learn individual reputation or retain a persistent identity representation.

## Observation schema

The existing 34 actions, action masks, market, physiology, map, resource accounting, and reward remain unchanged. The social input consists of four nearest visible neighbours within Chebyshev radius 2 (matching the original 5x5 observation square). Sort by squared distance, then relative y and x. Each slot contains 15 values: presence, signed relative x/y divided by 2, health/100, hunger/100, warmth/100, remaining tool durability/20, and eight one-hot previous-action categories (unknown, move, gather, consume, order, craft, rest, wait). Missing slots are all zero. Previous action refers to an attempted action in the preceding tick, not its success. Health, hunger, warmth, tool condition and previous action category are intentionally available simulated signals. No line-of-sight occlusion is modelled. No raw identity, cash, or inventories of neighbours are exposed.

`SocialModel` expands the Phase 6 input layer by 60 zero-initialised columns; all other trained weights are copied. At initialisation the added features have no learned effect. The `social-perception-v1` checkpoint schema records the feature layout. Old checkpoints can be loaded and expanded, but new social checkpoints require the social loader. Exact bitwise equality of logits across different input matrix shapes is not promised; tests check numerical equivalence. Future learning can compare visible features against zero-masked features using the same architecture. No training CLI is added here, deliberately.

## Diagnostics

`SocialWorld` records unordered agent pairs using stable IDs within each world. A contact is a pre-action Chebyshev distance <=2; adjacency is a pre-action Manhattan distance of 1. An encounter episode starts when a pair enters contact after being out of contact, including first contact. The observation only exposes four neighbours but the diagnostic counts all neighbours within radius. Transactions are matched globally by the existing market; we do not force spatial trading. Trade classifications use the positions before the tick's actions, which are the positions at clearing. Previously-met trades require contact on an earlier tick. They need not occur locally. Repeated encounters or transactions alone do not prove friendship, trust or cooperation.

Outputs: `config.json` (including hashes), `raw.csv` (world endpoints), `summary.csv` (aggregate metrics and exposure fractions), `pairs.csv` (every unordered initial-agent pair at each horizon, including zero interactions). Compare fractions rather than unnormalised counts when mortality differs. Pair identities are meaningful only within one world/policy trajectory. Endpoints share trajectories, so never sum 1,000 and 2,000 tick results. Zero-denominator fractions are reported as zero; inspect corresponding counts. Conservation checks cover resources, tools, durability, money, trade counts and encounter exposures.

## Pilot protocol

Evaluate frozen Phase 6G dispersed candidate in both layouts to isolate geography, and the independently selected Phase 6H regional candidate in regional worlds. Five common new seeds 81000–81004, 20 agents, horizons 1000 and 2000, global four-good market enabled. All checkpoints are expanded with zero new weights. This is a feasibility and social exposure diagnostic, not a comparison of learned social policies. There is no social action or additional reward yet. Preserve previous checkpoints and output directories.

Next: Phase 7B will introduce directed, voluntary transfers to adjacent agents and a matched feature-masked control. Phase 7C will introduce partner-specific memory and reputation. Neither is implemented by this patch.
