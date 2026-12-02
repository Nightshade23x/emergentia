"""Paired evaluation of frozen policies. Writes raw and aggregate CSV files."""
import argparse
import csv
from pathlib import Path
import torch
from emergentia.model import WorldConfig
from emergentia.world import World
from emergentia.policies import RandomPolicy, SurvivalPolicy
from emergentia.neural import NeuralPolicy, load_checkpoint
from emergentia.scenarios import SCENARIOS, scenario_config


def evaluate(scenarios, seeds, steps, agents, checkpoints, greedy=False):
    models = [(name, load_checkpoint(path)) for name, path in checkpoints]
    for scenario in scenarios:
        for seed in seeds:
            cfg = scenario_config(scenario, WorldConfig(seed=seed, population=agents))
            policies = [('random', RandomPolicy(seed+1)), ('survival', SurvivalPolicy(seed+1))]
            policies += [(name, NeuralPolicy(model, seed+1, greedy)) for name, model in models]
            for name, policy in policies:
                world = World(cfg)
                for _ in range(steps):
                    if not world.agents:
                        break
                    world.step(policy.choose_actions(world))
                m = world.metrics()
                eaten = m['total_consumed_food']
                yield dict(scenario=scenario, seed=seed, policy=name, horizon=steps,
                           ticks_elapsed=m['tick'], initial_population=cfg.population,
                           survivors=m['population'], survival_fraction=m['survival_fraction'],
                           agent_ticks=m['agent_ticks'], food_consumed=eaten,
                           wasted_relief=m['total_wasted_relief'],
                           possible_relief=eaten*cfg.food_hunger_relief,
                           food_waste_fraction=m['food_waste_fraction'],
                           food_per_100_agent_ticks=100*eaten/m['agent_ticks'] if m['agent_ticks'] else None,
                           mean_health=m['mean_health'], mean_hunger=m['mean_hunger'],
                           mean_lifetime=m['mean_lifetime_so_far'])


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['scenario'], row['policy']), []).append(row)
    for (scenario, policy), group in groups.items():
        sums = {k:sum(r[k] for r in group) for k in ('initial_population','survivors','agent_ticks','food_consumed','wasted_relief','possible_relief')}
        yield dict(scenario=scenario, policy=policy, worlds=len(group), **sums,
                   survival_fraction=sums['survivors']/sums['initial_population'],
                   mean_lifetime=sums['agent_ticks']/sums['initial_population'],
                   food_waste_fraction=sums['wasted_relief']/sums['possible_relief'] if sums['possible_relief'] else None,
                   food_per_100_agent_ticks=100*sums['food_consumed']/sums['agent_ticks'] if sums['agent_ticks'] else None)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', nargs=2, action='append', metavar=('LABEL','PATH'), required=True)
    p.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(30200,30210)))
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--agents', type=int, default=20)
    p.add_argument('--greedy', action='store_true')
    p.add_argument('--out', type=Path, default=Path('runs/phase04/evaluation'))
    a=p.parse_args()
    labels=[name for name,_ in a.checkpoint]
    if len(set(labels))!=len(labels) or set(labels)&{'random','survival'} or min(a.steps,a.agents)<1:
        p.error('Unique checkpoint labels (not random or survival) and positive steps/agents required')
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.scenarios)) != len(a.scenarios):
        p.error('Seeds and scenarios must be unique')
    torch.set_num_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for row in evaluate(a.scenarios,a.seeds,a.steps,a.agents,a.checkpoint,a.greedy):
        rows.append(row)
        print(f"{row['scenario']:9} {row['seed']} {row['policy']:15} survival={row['survival_fraction']:.1%}",flush=True)
    write_csv(a.out/'raw.csv',rows)
    summary=list(summarize(rows))
    write_csv(a.out/'summary.csv',summary)
    for row in summary:
        waste = row['food_waste_fraction']
        waste_text = f'{waste:.1%}' if waste is not None else 'N/A'
        print(f"{row['scenario']:9} {row['policy']:15} survival={row['survival_fraction']:.1%} waste={waste_text} food/100 agent-ticks={row['food_per_100_agent_ticks']:.2f}")

if __name__=='__main__': main()
