"""Phase 5C: assisted PPO with fixed, role-balanced neural cohorts."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from random import Random
import torch
from torch.distributions import Categorical
from .economy import ECON_ACTIONS, GOODS, EconomyConfig, MarketBenchmark
from .economy_b import CurriculumTrainer, PersistentWorld, STAGES, fresh, write_csv
from .economy_neural import economy_observations, load_economy, save_economy, EconomyNeuralPolicy
from .economy_training import economy_potential
from .model import WorldConfig
from .training import GAMMA


class MixedWorld(PersistentWorld):
    def __init__(self, config, economy, ttl, reserve, learners):
        super().__init__(config, economy, ttl, reserve)
        if learners < 2 or learners > config.population or learners % 2 or config.population % 2:
            raise ValueError('Use even population and even learner count >= 2')
        rng = Random(config.seed + 39587)
        self.learners = frozenset(aid for good in GOODS for aid in rng.sample(
            sorted(i for i in self.agents if self.capabilities[i] == good), learners // 2))
        self.initial_ids = frozenset(self.agents)
        self.learner_ticks = 0
        self.learner_actions = Counter()

    def step(self, actions):
        self.learner_ticks += len(self.learners & self.agents.keys())
        for aid, action in actions.items():
            if aid in self.learners:
                self.learner_actions[f'{self.capabilities[aid].value}:{action.value}'] += 1
        return super().step(actions)

    def metrics(self):
        m = super().metrics()
        alive = self.learners & self.agents.keys()
        counts = Counter()
        for t in self.ledger:
            b, s = t.buyer in self.learners, t.seller in self.learners
            counts['neural_neural' if b and s else 'mixed' if b or s else 'scripted_scripted'] += 1
            if b: counts[f'neural_bought_{t.good}'] += 1
            if s: counts[f'neural_sold_{t.good}'] += 1
        m.update(neural_initial=len(self.learners), neural_survivors=len(alive),
                 neural_survival=len(alive)/len(self.learners), neural_agent_ticks=self.learner_ticks,
                 neural_mean_lifetime=self.learner_ticks/len(self.learners),
                 scripted_initial=len(self.initial_ids-self.learners),
                 scripted_survivors=len(self.agents.keys()-self.learners),
                 neural_food_survivors=sum(self.capabilities[i]==GOODS[0] for i in alive),
                 neural_wood_survivors=sum(self.capabilities[i]==GOODS[1] for i in alive),
                 learner_actions=dict(self.learner_actions),
                 **{k:counts[k] for k in ('neural_neural','mixed','scripted_scripted','neural_bought_food','neural_bought_wood','neural_sold_food','neural_sold_wood')})
        return m


def learner_observations(world):
    ids, obs = economy_observations(world)
    indices = [j for j, aid in enumerate(ids) if aid in world.learners]
    return [ids[j] for j in indices], obs[indices]


def scripted_actions(world, benchmark):
    occupied = {a.position for a in world.agents.values()}
    return {i: benchmark.choose(world, i, occupied) for i in sorted(world.agents) if i not in world.learners}


class AssistedTrainer(CurriculumTrainer):
    def __init__(self, seed, horizon, agents, warm_start, stage, ttl, entropy, lr, learners):
        self.learners = learners
        super().__init__(seed, horizon, agents, warm_start, stage, ttl, entropy, lr)

    def new_world(self):
        seed = self.seed + self.episode
        self.benchmark = MarketBenchmark(seed + 100000)
        return MixedWorld(WorldConfig(seed=seed,population=self.agents),self.economy,self.ttl,self.reserve,self.learners)

    @torch.no_grad()
    def collect(self, ticks):
        rows = []
        for _ in range(ticks):
            w = self.world
            ids, obs = learner_observations(w)
            logits, values = self.model(obs)
            dist = Categorical(logits=logits)
            actions = dist.sample(); logp = dist.log_prob(actions)
            previous = [economy_potential(w,i) for i in ids]
            joint = scripted_actions(w,self.benchmark)
            joint.update({i:ECON_ACTIONS[j] for i,j in zip(ids,actions.tolist())})
            w.step(joint)
            next_ids, next_obs = learner_observations(w)
            boundary = not next_ids or w.tick >= self.horizon
            next_by_id = dict(zip(next_ids,self.model(next_obs)[1].tolist())) if next_ids else {}
            for j, aid in enumerate(ids):
                alive = aid in w.agents
                r = (.1+GAMMA*economy_potential(w,aid) if alive else -5.)-previous[j]
                if aid in w.last_food_waste: r -= .02+.08*w.last_food_waste[aid]/w.config.food_hunger_relief
                if aid in w.last_burn_waste: r -= .02+.08*w.last_burn_waste[aid]/w.economy.warmth_relief
                rows.append(dict(key=(self.episode,aid),obs=obs[j],action=actions[j],logp=logp[j],value=values[j].item(),reward=r,next_value=next_by_id.get(aid,0.),boundary=boundary or not alive))
            if boundary:
                self.completed.append(w.metrics()); self.episode+=1; self.world=self.new_world()
        return rows


class MixedPolicy:
    def __init__(self, model, seed):
        self.neural = EconomyNeuralPolicy(model,seed+100000)
        self.benchmark = MarketBenchmark(seed+100000)
    def choose_actions(self,w):
        # Sample only learner actions; scripted actions never enter PPO.
        ids, obs = learner_observations(w)
        actions = scripted_actions(w,self.benchmark)
        if ids:
            with torch.no_grad():
                logits,_ = self.neural.model(obs)
                idx = torch.multinomial(logits.softmax(-1),1,generator=self.neural.generator).squeeze(-1)
            actions.update({i:ECON_ACTIONS[j] for i,j in zip(ids,idx.tolist())})
        return actions


def simulate(seed, steps, agents, learners, model, trade=True, stage='bridge', ttl=12, render=False):
    specialised,reserve=STAGES[stage]
    w=MixedWorld(WorldConfig(seed=seed,population=agents),EconomyConfig(trade_enabled=trade,specialised=specialised),ttl,reserve,learners)
    p=MixedPolicy(model,seed)
    if render:
        from .viewer import run_viewer
        run_viewer(w,p,15)
    else:
        for _ in range(steps):
            if not w.agents: break
            w.step(p.choose_actions(w))
    return w


FIELDS=('neural_initial','neural_survivors','neural_agent_ticks','scripted_initial','scripted_survivors','neural_food_survivors','neural_wood_survivors','trades','neural_neural','mixed','scripted_scripted','neural_bought_food','neural_bought_wood','neural_sold_food','neural_sold_wood')

def train(a):
    fresh(a.out)
    t=AssistedTrainer(a.seed,a.horizon,a.agents,a.warm_start,a.stage,a.ttl,a.entropy,a.lr,a.learners)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    (a.out/'config.json').write_text(json.dumps(config,indent=2))
    with (a.out/'training.csv').open('w',newline='') as f,(a.out/'episodes.jsonl').open('w') as ef:
        wr=csv.writer(f); wr.writerow(['update','samples','episodes','recent_neural_survival','recent_neural_lifetime','recent_neural_bought_food','recent_neural_bought_wood','recent_neural_sold_food','recent_neural_sold_wood','loss','policy_loss','value_loss','entropy'])
        for u in range(1,a.updates+1):
            before=len(t.completed); rows=t.collect(a.rollout); loss=t.update(rows)
            for m in t.completed[before:]: ef.write(json.dumps({'update':u,**m})+'\n')
            ef.flush(); recent=t.completed[-10:]
            av=lambda k: sum(m[k] for m in recent)/len(recent) if recent else None
            record=[u,len(rows),len(t.completed),*[av(k) for k in ('neural_survival','neural_mean_lifetime','neural_bought_food','neural_bought_wood','neural_sold_food','neural_sold_wood')],*loss]
            wr.writerow(record); f.flush()
            if u==1 or u%10==0 or u==a.updates: print(f'{u}/{a.updates} | neural survival={record[3]} | lifetime={record[4]} | buys={record[5:7]} | sales={record[7:9]}',flush=True)
            if u%25==0 or u==a.updates:
                for name in (f'update-{u:04d}.pt','latest.pt'): save_economy(t.model,a.out/name,update=u,stage=a.stage,seed=a.seed,learners=a.learners,ttl=a.ttl)


def evaluate(a):
    fresh(a.out); rows=[]
    with (a.out/'diagnostics.jsonl').open('w') as f:
        for label,path in a.checkpoint:
            model=load_economy(path)
            for learners in a.learners:
                for trade in ([True,False] if a.ablate else [True]):
                    for seed in a.seeds:
                        w=simulate(seed,a.steps,a.agents,learners,model,trade,a.stage,a.ttl)
                        m=w.metrics(); prefix=dict(policy=label,learners=learners,trade_enabled=trade,seed=seed)
                        rows.append({**prefix,**{k:m[k] for k in FIELDS}})
                        f.write(json.dumps({**prefix,**m})+'\n')
                        print(label,learners,trade,seed,m['neural_survivors'],m['trades'],flush=True)
    write_csv(a.out/'raw.csv',rows)
    summary=[]
    for key in dict.fromkeys((r['policy'],r['learners'],r['trade_enabled']) for r in rows):
        group=[r for r in rows if (r['policy'],r['learners'],r['trade_enabled'])==key]
        total=lambda k:sum(r[k] for r in group)
        n=total('neural_initial'); s=total('scripted_initial')
        summary.append(dict(policy=key[0],learners=key[1],trade_enabled=key[2],worlds=len(group),neural_survival=total('neural_survivors')/n,neural_mean_lifetime=total('neural_agent_ticks')/n,scripted_survival=total('scripted_survivors')/s if s else None,neural_food_survival=2*total('neural_food_survivors')/n,neural_wood_survival=2*total('neural_wood_survivors')/n,**{k:total(k) for k in FIELDS}))
    write_csv(a.out/'summary.csv',summary)
    (a.out/'config.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    for command in ('train','evaluate','run'):
        q=sub.add_parser(command); q.add_argument('--stage',choices=STAGES,default='bridge'); q.add_argument('--agents',type=int,default=20); q.add_argument('--ttl',type=int,default=12)
        if command=='train':
            q.add_argument('--learners',type=int,default=4); q.add_argument('--seed',type=int,default=18000); q.add_argument('--horizon',type=int,default=600); q.add_argument('--updates',type=int,default=200); q.add_argument('--rollout',type=int,default=256); q.add_argument('--warm-start',type=Path,required=True); q.add_argument('--out',type=Path,required=True); q.add_argument('--entropy',type=float,default=.02); q.add_argument('--lr',type=float,default=1e-4)
        elif command=='evaluate':
            q.add_argument('--learners',type=int,nargs='+',default=[4]); q.add_argument('--checkpoint',nargs=2,action='append',required=True); q.add_argument('--seeds',type=int,nargs='+',default=list(range(55000,55010))); q.add_argument('--steps',type=int,default=600); q.add_argument('--ablate',action='store_true'); q.add_argument('--out',type=Path,required=True)
        else:
            q.add_argument('--learners',type=int,default=4); q.add_argument('--checkpoint',type=Path,required=True); q.add_argument('--seed',type=int,default=55000); q.add_argument('--steps',type=int,default=600); q.add_argument('--no-trade',action='store_true'); q.add_argument('--render',action='store_true')
    a=p.parse_args(); torch.set_num_threads(1)
    counts=a.learners if isinstance(a.learners,list) else [a.learners]
    if a.agents%2 or a.ttl<1 or any(n<2 or n>a.agents or n%2 for n in counts): p.error('Use even counts, 2 <= learners <= agents, and positive ttl')
    if a.command=='train':
        if min(a.horizon,a.updates,a.rollout)<1 or not 0<=a.entropy<=1 or not 0<a.lr<=.01: p.error('Invalid training settings')
        train(a)
    elif a.steps<1: p.error('Positive steps required')
    elif a.command=='evaluate': evaluate(a)
    else: print(json.dumps(simulate(a.seed,a.steps,a.agents,a.learners,load_economy(a.checkpoint),not a.no_trade,a.stage,a.ttl,a.render).metrics(),indent=2))

if __name__=='__main__': main()
