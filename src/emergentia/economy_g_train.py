"""Phase 5G: adapt a frozen-policy candidate to the selected economic mechanism."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.distributions import Categorical

from .economy import ECON_ACTIONS
from .economy_b import STAGES, fresh
from .economy_e import HorizonTrainer
from .economy_f import OrderActorCritic, load_order, save_order
from .economy_g import CONDITIONS, make_world, mechanism_observations
from .economy_training import economy_potential
from .training import GAMMA


class MechanismTrainer(HorizonTrainer):
    """All-neural PPO with identical action masks for policy, reference and bootstrap."""
    def __init__(self, seed, horizon, agents, warm_start, stage, ttl, entropy, lr,
                 beta, gae_lambda, condition):
        # Load the expanded checkpoint directly; never transfer it through the old schema.
        torch.manual_seed(seed)
        self.model = load_order(warm_start)
        if not isinstance(self.model, OrderActorCritic):
            raise ValueError('Phase 5G training requires a Phase 5F checkpoint')
        self.model.train()
        self.reference = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)
        self.seed, self.horizon, self.agents = seed, horizon, agents
        self.stage, self.ttl, self.condition = stage, ttl, condition
        self.entropy, self.beta, self.gae_lambda = entropy, beta, gae_lambda
        self.episode, self.completed, self.last_kl = 0, [], 0.0
        self.world = self.new_world()

    def new_world(self):
        return make_world(self.seed+self.episode,self.agents,self.stage,self.ttl,self.condition)

    @torch.no_grad()
    def collect(self, ticks):
        rows = []
        for _ in range(ticks):
            w = self.world
            ids, obs = mechanism_observations(w, self.model)
            if w.dedupe:
                w.masked_opportunities += sum(w.redundant_order(i) is not None for i in ids)
            logits, values = self.model(obs)
            dist = Categorical(logits=logits)
            actions = dist.sample()
            logp = dist.log_prob(actions)
            previous = [economy_potential(w,i) for i in ids]
            w.step({i:ECON_ACTIONS[j] for i,j in zip(ids,actions.tolist())})
            next_ids, next_obs = mechanism_observations(w,self.model)
            boundary = not next_ids or w.tick >= self.horizon
            next_by_id = dict(zip(next_ids,self.model(next_obs)[1].tolist())) if next_ids else {}
            for j, aid in enumerate(ids):
                alive = aid in w.agents
                r = (.1+GAMMA*economy_potential(w,aid) if alive else -5.)-previous[j]
                if aid in w.last_food_waste:
                    r -= .02+.08*w.last_food_waste[aid]/w.config.food_hunger_relief
                if aid in w.last_burn_waste:
                    r -= .02+.08*w.last_burn_waste[aid]/w.economy.warmth_relief
                rows.append(dict(key=(self.episode,aid),obs=obs[j],action=actions[j],
                    logp=logp[j],value=values[j].item(),reward=r,
                    next_value=next_by_id.get(aid,0.),boundary=boundary or not alive))
            if boundary:
                self.completed.append(w.metrics())
                self.episode+=1
                self.world=self.new_world()
        return rows


def train(a):
    if not a.warm_start.is_file():
        raise SystemExit(f'Missing checkpoint: {a.warm_start}')
    digest=hashlib.sha256(a.warm_start.read_bytes()).hexdigest()
    t=MechanismTrainer(a.seed,a.horizon,a.agents,a.warm_start,a.stage,a.ttl,
                        a.entropy,a.lr,a.beta,a.gae_lambda,a.condition)
    fresh(a.out)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    cfg.update(reference_sha256=digest,gamma=GAMMA,kl_direction='reference||policy',
               all_neural=True,torch_version=str(torch.__version__),aware=t.model.aware)
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    with (a.out/'training.csv').open('w',newline='',encoding='utf-8') as f, \
         (a.out/'episodes.jsonl').open('w',encoding='utf-8') as ef:
        wr=csv.writer(f)
        wr.writerow(['update','samples','episodes','recent_survival','recent_mean_lifetime',
                     'recent_food_survival','recent_wood_survival','recent_trades',
                     'recent_wood_gathered','recent_wood_burned','recent_cold_deaths',
                     'recent_replacements','recent_identical_resubmissions','recent_estate_coins',
                     'loss','policy_loss','value_loss','entropy','reference_kl'])
        for u in range(1,a.updates+1):
            before=len(t.completed)
            rows=t.collect(a.rollout)
            loss=t.update(rows)
            for m in t.completed[before:]:
                ef.write(json.dumps({'update':u,**m})+'\n')
            ef.flush()
            recent=t.completed[-10:]
            av=lambda fn:sum(fn(m) for m in recent)/len(recent) if recent else None
            record=[u,len(rows),len(t.completed),av(lambda m:m['neural_survival']),
                    av(lambda m:m['neural_mean_lifetime']),
                    av(lambda m:2*m['neural_food_survivors']/a.agents),
                    av(lambda m:2*m['neural_wood_survivors']/a.agents),
                    av(lambda m:m['trades']),av(lambda m:m['total_gathered']['wood']),
                    av(lambda m:m['wood_burned']),av(lambda m:m['cold_deaths']),
                    av(lambda m:m['order_events'].get('replaced',0)),
                    av(lambda m:m['identical_resubmissions']),av(lambda m:m['estate_coins']),
                    *loss,t.last_kl]
            wr.writerow(record); f.flush()
            if u==1 or u%10==0 or u==a.updates:
                print(f'{u}/{a.updates} | survival={record[3]} | lifetime={record[4]} | '
                      f'wood survival={record[6]} | KL={t.last_kl:.5f}',flush=True)
            if u%a.save_every==0 or u==a.updates:
                for name in (f'update-{u:04d}.pt','latest.pt'):
                    save_order(t.model,a.out/name,update=u,stage=a.stage,seed=a.seed,
                               learners=a.agents,ttl=a.ttl,beta=a.beta,reference_sha256=digest,
                               gamma=GAMMA,gae_lambda=a.gae_lambda,condition=a.condition,
                               horizon=a.horizon)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('train')
    q.add_argument('--stage',choices=STAGES,default='bridge')
    q.add_argument('--condition',choices=CONDITIONS,default='dedupe')
    q.add_argument('--agents',type=int,default=20)
    q.add_argument('--ttl',type=int,default=12)
    q.add_argument('--seed',type=int,default=24000)
    q.add_argument('--horizon',type=int,default=1000)
    q.add_argument('--rollout',type=int,default=128)
    q.add_argument('--updates',type=int,default=100)
    q.add_argument('--save-every',type=int,default=25)
    q.add_argument('--lr',type=float,default=1e-4)
    q.add_argument('--entropy',type=float,default=.02)
    q.add_argument('--beta',type=float,default=1.)
    q.add_argument('--gae-lambda',type=float,default=.98)
    q.add_argument('--warm-start',type=Path,required=True)
    q.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if (a.agents<2 or a.agents%2 or min(a.ttl,a.horizon,a.rollout,a.updates,a.save_every)<1
        or not 0<a.lr<=.01 or not 0<=a.entropy<=1 or not 0<=a.beta<=100 or not 0<=a.gae_lambda<=1):
        p.error('Invalid training settings')
    torch.set_num_threads(1)
    train(a)


if __name__=='__main__':
    main()
