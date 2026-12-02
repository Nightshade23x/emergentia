"""Train a Phase 5 economy policy using the existing PPO update implementation."""
import argparse, csv, json
from pathlib import Path
from dataclasses import asdict
import torch
from torch.distributions import Categorical
from .model import WorldConfig, Resource
from .economy import EconomyWorld, EconomyConfig, ECON_ACTIONS
from .economy_neural import EconomyActorCritic, economy_observations, transfer, save_economy, load_economy
from .training import Trainer, potential, GAMMA

def economy_potential(w,aid):
    a=w.agents[aid]
    return potential(a)+1.5*w.warmth[aid]/100 + .5*min(a.inventory[Resource.WOOD],3)/3

class EconomyTrainer(Trainer):
    def __init__(self,seed=14000,horizon=600,agents=20,warm_start=None,trade_enabled=True,specialised=True):
        torch.manual_seed(seed)
        self.seed=seed; self.horizon=horizon; self.agents=agents; self.episode=0
        self.economy=EconomyConfig(trade_enabled=trade_enabled,specialised=specialised)
        if warm_start:
            schema=torch.load(warm_start,map_location='cpu',weights_only=True)['schema']
            self.model=load_economy(warm_start) if schema=='economy-v1' else transfer(warm_start)
        else:
            self.model=EconomyActorCritic()
        self.model.train()
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=3e-4,eps=1e-5)
        self.completed=[]; self.world=self.new_world()
    def new_world(self):
        return EconomyWorld(WorldConfig(seed=self.seed+self.episode,population=self.agents),self.economy)
    @torch.no_grad()
    def collect(self,ticks):
        rows=[]
        for _ in range(ticks):
            ids,obs=economy_observations(self.world); logits,values=self.model(obs)
            dist=Categorical(logits=logits); actions=dist.sample(); logp=dist.log_prob(actions)
            previous=[economy_potential(self.world,aid) for aid in ids]
            self.world.step({aid:ECON_ACTIONS[j] for aid,j in zip(ids,actions.tolist())})
            boundary=not self.world.agents or self.world.tick>=self.horizon
            next_ids,next_obs=economy_observations(self.world); _,nv=self.model(next_obs)
            next_by_id=dict(zip(next_ids,nv.tolist()))
            for j,aid in enumerate(ids):
                alive=aid in self.world.agents
                r=(.1+GAMMA*economy_potential(self.world,aid) if alive else -5.)-previous[j]
                if aid in self.world.last_food_waste: r-=.02+.08*self.world.last_food_waste[aid]/self.world.config.food_hunger_relief
                if aid in self.world.last_burn_waste: r-=.02+.08*self.world.last_burn_waste[aid]/self.world.economy.warmth_relief
                rows.append(dict(key=(self.episode,aid),obs=obs[j],action=actions[j],logp=logp[j],value=values[j].item(),reward=r,next_value=next_by_id.get(aid,0.),boundary=boundary or not alive))
            if boundary:
                self.completed.append(self.world.metrics()); self.episode+=1; self.world=self.new_world()
        return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=14000); p.add_argument('--horizon',type=int,default=600)
    p.add_argument('--agents',type=int,default=20); p.add_argument('--updates',type=int,default=300)
    p.add_argument('--rollout',type=int,default=128); p.add_argument('--threads',type=int,default=1)
    p.add_argument('--warm-start',type=Path); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--no-trade',action='store_true'); p.add_argument('--unrestricted',action='store_true')
    a=p.parse_args()
    if min(a.horizon,a.agents,a.updates,a.rollout,a.threads)<1: p.error('Positive counts required')
    if a.out.exists() and any(a.out.iterdir()): p.error('Choose an empty output directory')
    torch.set_num_threads(a.threads); a.out.mkdir(parents=True,exist_ok=True)
    t=EconomyTrainer(a.seed,a.horizon,a.agents,a.warm_start,not a.no_trade,not a.unrestricted)
    (a.out/'config.json').write_text(json.dumps({**vars(a),'out':str(a.out),'warm_start':str(a.warm_start) if a.warm_start else None,'economy':asdict(t.economy)},indent=2))
    print('Parameters:',sum(p.numel() for p in t.model.parameters()),flush=True)
    with (a.out/'training.csv').open('w',newline='') as f,(a.out/'episodes.jsonl').open('w') as ef:
        w=csv.writer(f); w.writerow(['update','samples','episodes','recent_survival','recent_trades','recent_food_trades','recent_wood_trades','loss','policy_loss','value_loss','entropy'])
        for u in range(1,a.updates+1):
            before=len(t.completed); rows=t.collect(a.rollout); loss=t.update(rows)
            for m in t.completed[before:]: ef.write(json.dumps({'update':u,**m})+'\n')
            ef.flush(); recent=t.completed[-10:]
            avg=lambda k: sum(m[k] for m in recent)/len(recent) if recent else None
            record=[u,len(rows),len(t.completed),avg('survival_fraction'),avg('trades'),avg('food_trades'),avg('wood_trades'),*loss]
            w.writerow(record); f.flush()
            if u==1 or u%10==0 or u==a.updates: print(f'Update {u}/{a.updates} | episodes={len(t.completed)} | survival={avg("survival_fraction")} | trades={avg("trades")}',flush=True)
            if u%25==0 or u==a.updates:
                for name in (f'update-{u:04d}.pt','latest.pt'): save_economy(t.model,a.out/name,update=u,seed=a.seed,economy=asdict(t.economy))
if __name__=='__main__': main()
