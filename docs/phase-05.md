# Phase 5 — Currency and voluntary exchange

## Environment and rules

The new economy module is separate from the Phase 4 environment. Food and wood are useful for survival: food relieves hunger by up to 30 points and burning wood restores up to 40 warmth. Warmth decreases by one per tick and zero warmth causes three additional health damage per tick (after the existing health update). Wood regenerates one unit per eligible tile every 15 ticks. Food follows the standard Phase 4 rules. Each agent starts with 100 coins and no goods. The world uses seed-shuffled, approximately balanced production capabilities: each agent can gather either food or wood, not both, in the default treatment. This is an imposed constraint, not learned specialisation. The unrestricted treatment removes the gathering restriction. Stone is not traded in this phase.

Each agent chooses one action per tick. Buy/sell offers are for one unit of food or wood at 1, 2 or 4 coins. Offers are simultaneous and valid for one tick. Orders are checked against balances/inventory, then matched by best bid and lowest ask with seeded random tie breaks. Compatible offers clear at the integer floor of their midpoint. Trading happens before biological updates, and there is no market fee. Balances of dead agents are recorded as estates, not recirculated. Goods remaining at death are recorded as lost inventory. Trade is global rather than distance-limited. No debt, contracts, persistent order book or exogenous market maker is included.

## Neural policy

141 features: the 131 old observations, warmth, normalized cash (clipped at 200), two capability indicators, and last trade price / best previous bid / best previous ask per good. An additional 21-element action mask is used by the actor but not fed into the encoder. There are 21 actions (8 original, 1 burn, 12 orders), two 128-unit hidden layers and a critic. Feasibility masking removes impossible orders, gathering, eating and burning. No money or transaction bonus is used. Reward is survival + potential shaping for biological condition and bounded food/wood reserves, plus consumption and waste penalties for both food and wood. The old PPO update code is reused. Warm-starting from Phase 4 transfers compatible weights; warm-starting from Phase 5 restores model weights only, not optimizer or RNG state.

## Commands

```powershell
python -m emergentia.economy_lab run --seed 40100 --render
python -m emergentia.economy_lab run --seed 40100 --no-trade --steps 1000
python -m emergentia.economy_training --updates 5 --warm-start runs/phase04/efficient/latest.pt --out runs/phase05/smoke
python -m emergentia.economy_training --updates 400 --horizon 600 --warm-start runs/phase04/efficient/latest.pt --out runs/phase05/economy
python -m emergentia.economy_lab run --checkpoint runs/phase05/economy/latest.pt --seed 40100 --render
python -m emergentia.economy_lab evaluate --checkpoint runs/phase05/economy/latest.pt --steps 1000 --out runs/phase05/evaluation
```

The evaluation pairs the same world seeds across the market benchmark and neural policy, each with and without trade. `--unrestricted` removes production restrictions; use a separately trained unrestricted policy for comparisons of learned specialisation. Turning trade off at inference time is an ablation, not an independently trained control. `cash_gini` measures cash inequality among surviving agents only and is undefined for extinction or zero total cash. Last prices default to 2 before the first transaction, not observed market prices. `transactions.csv` contains the complete ledger. Viewer rings indicate production capability; yellow links indicate very recent trades. Rendering runs until closed rather than respecting `--steps`.

## Verification and limitations

The scripted market benchmark sustained 200/200 agents across ten 1,000-tick worlds (seeds 40100–40109), with 6,300 trades; its no-trade counterpart survived 0/200. This is expected under the imposed restrictions. A separate 12-update PPO pilot transferred from the older 60-update Phase 3 checkpoint and achieved 247 trades across two 600-tick evaluation worlds, with 0/40 survivors. It is not evidence of learned sustainable cooperation. Test the locally trained Phase 4 model and preserve logs; multiple independent training seeds will be necessary for research conclusions. The graphical viewer was syntax-checked but not launched in the build environment.
