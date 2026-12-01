"""Paired-seed survival benchmarks; outputs CSV to stdout."""
import argparse
import csv
import sys
from emergentia.model import WorldConfig
from emergentia.policies import RandomPolicy, SurvivalPolicy
from emergentia.world import World


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    writer = csv.writer(sys.stdout)
    writer.writerow(['policy', 'seed', 'ticks', 'initial_population', 'survivors', 'survival_fraction', 'food_consumed', 'mean_lifetime_so_far'])
    for seed in args.seeds:
        for name, cls in [('random', RandomPolicy), ('survival', SurvivalPolicy)]:
            world = World(WorldConfig(seed=seed))
            policy = cls(seed + 1)
            for _ in range(args.steps):
                world.step(policy.choose_actions(world))
            m = world.metrics()
            writer.writerow([name, seed, m['tick'], m['initial_population'], m['population'], m['survival_fraction'], m['total_consumed_food'], m['mean_lifetime_so_far']])


if __name__ == '__main__':
    main()
