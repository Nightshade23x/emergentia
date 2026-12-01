"""Compare a frozen neural policy on paired, held-out world seeds."""
import argparse
import csv
import sys
import torch
from emergentia.model import WorldConfig
from emergentia.world import World
from emergentia.policies import RandomPolicy, SurvivalPolicy
from emergentia.neural import NeuralPolicy, load_checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(20000,20010)))
    p.add_argument('--agents',type=int,default=20)
    p.add_argument('--greedy',action='store_true')
    a=p.parse_args()
    if min(a.steps,a.agents)<1: p.error('Positive steps and agents required')
    torch.set_num_threads(1)
    model=load_checkpoint(a.checkpoint)
    writer=csv.writer(sys.stdout)
    writer.writerow(['policy','seed','ticks','initial_population','survivors','survival_fraction','food_consumed','mean_lifetime_so_far','mean_health','mean_hunger','mean_energy'])
    for seed in a.seeds:
        for name,policy in [('random',RandomPolicy(seed+1)),('survival',SurvivalPolicy(seed+1)),('neural',NeuralPolicy(model,seed+1,a.greedy))]:
            world=World(WorldConfig(seed=seed,population=a.agents))
            for _ in range(a.steps): world.step(policy.choose_actions(world))
            m=world.metrics()
            writer.writerow([name,seed,*[m[k] for k in ('tick','initial_population','population','survival_fraction','total_consumed_food','mean_lifetime_so_far','mean_health','mean_hunger','mean_energy')]])

if __name__=='__main__': main()
