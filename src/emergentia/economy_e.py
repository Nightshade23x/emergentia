"""Phase 5E: controlled GAE horizon experiments with anchored PPO."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.distributions import Categorical

from .economy_b import STAGES, fresh
from .economy_d import AnchoredTrainer, reference_kl
from .economy_neural import save_economy
from .training import GAMMA, LAMBDA


def horizon_advantages(rows, gae_lambda=LAMBDA):
    """Independent per-agent GAE, with unchanged discount and bootstrap rules."""
    future = {}
    result = []
    for row in reversed(rows):
        key = row['key']
        delta = row['reward'] + GAMMA*row['next_value'] - row['value']
        adv = delta + GAMMA*gae_lambda*(0. if row['boundary'] else future.get(key, 0.))
        future[key] = adv
        result.append(adv)
    return torch.tensor(result[::-1], dtype=torch.float32)


class HorizonTrainer(AnchoredTrainer):
    def __init__(self, seed, horizon, agents, warm_start, stage, ttl, entropy, lr,
                 learners, beta, gae_lambda=LAMBDA):
        if not 0 <= gae_lambda <= 1:
            raise ValueError('GAE lambda must lie in [0, 1]')
        super().__init__(seed, horizon, agents, warm_start, stage, ttl, entropy, lr, learners, beta)
        self.gae_lambda = gae_lambda

    def update(self, rows, epochs=4, batch_size=256):
        obs = torch.stack([r['obs'] for r in rows])
        acts = torch.stack([r['action'] for r in rows])
        old = torch.stack([r['logp'] for r in rows])
        adv = horizon_advantages(rows, self.gae_lambda)
        returns = adv + torch.tensor([r['value'] for r in rows])
        adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        with torch.no_grad():
            ref_logits, _ = self.reference(obs)
        totals = torch.zeros(4)
        batches = 0
        for _ in range(epochs):
            for ix in torch.randperm(len(rows)).split(batch_size):
                logits, values = self.model(obs[ix])
                dist = Categorical(logits=logits)
                ratio = (dist.log_prob(acts[ix])-old[ix]).exp()
                pl = -torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
                vl = (values-returns[ix]).square().mean()
                ent = dist.entropy().mean()
                loss = pl+.5*vl-self.entropy*ent
                if self.beta:
                    loss = loss + self.beta*reference_kl(ref_logits[ix], logits)
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),.5)
                self.optimizer.step()
                totals += torch.tensor([loss.item(),pl.item(),vl.item(),ent.item()])
                batches += 1
        with torch.no_grad():
            self.last_kl = max(0.,reference_kl(ref_logits,self.model(obs)[0]).item())
        return (totals/batches).tolist()


def train(a):
    # Validate the input before creating a results folder.
    if not a.warm_start.is_file():
        raise SystemExit(f'Missing warm-start checkpoint: {a.warm_start}')
    digest = hashlib.sha256(a.warm_start.read_bytes()).hexdigest()
    t = HorizonTrainer(a.seed,a.horizon,a.agents,a.warm_start,a.stage,a.ttl,
                        a.entropy,a.lr,a.learners,a.beta,a.gae_lambda)
    fresh(a.out)
    cfg = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    cfg.update(reference_sha256=digest, kl_direction='reference||policy', gamma=GAMMA,
               checkpoint_interval=a.save_every)
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    with (a.out/'training.csv').open('w',newline='',encoding='utf-8') as f, \
         (a.out/'episodes.jsonl').open('w',encoding='utf-8') as ef:
        wr = csv.writer(f)
        wr.writerow(['update','samples','episodes','recent_neural_survival',
            'recent_scripted_survival','recent_total_survival','recent_neural_lifetime',
            'recent_neural_bought_food','recent_neural_bought_wood',
            'recent_neural_sold_food','recent_neural_sold_wood',
            'recent_neural_to_scripted_sales','recent_estate_coins',
            'loss','policy_loss','value_loss','entropy','reference_kl'])
        for u in range(1,a.updates+1):
            before = len(t.completed)
            rows = t.collect(a.rollout)
            loss = t.update(rows)
            for m in t.completed[before:]:
                ef.write(json.dumps({'update':u,**m})+'\n')
            ef.flush()
            recent = t.completed[-10:]
            av = lambda fn: sum(fn(m) for m in recent)/len(recent) if recent else None
            record = [u,len(rows),len(t.completed),av(lambda m:m['neural_survival']),
                av(lambda m:m['scripted_survivors']/m['scripted_initial']) if a.learners<a.agents else None,
                av(lambda m:(m['neural_survivors']+m['scripted_survivors'])/a.agents),
                *[av(lambda m:m[k]) for k in ('neural_mean_lifetime','neural_bought_food',
                    'neural_bought_wood','neural_sold_food','neural_sold_wood')],
                av(lambda m:m['neural_sold_food']+m['neural_sold_wood']-m['neural_neural']),
                av(lambda m:m['estate_coins']),*loss,t.last_kl]
            wr.writerow(record); f.flush()
            if u==1 or u%10==0 or u==a.updates:
                print(f'{u}/{a.updates} | neural={record[3]} | scripted={record[4]} | '
                      f'total={record[5]} | reference KL={t.last_kl:.5f}',flush=True)
            if u%a.save_every==0 or u==a.updates:
                for name in (f'update-{u:04d}.pt','latest.pt'):
                    save_economy(t.model,a.out/name,update=u,stage=a.stage,seed=a.seed,
                        learners=a.learners,ttl=a.ttl,beta=a.beta,reference_sha256=digest,
                        gamma=GAMMA,gae_lambda=a.gae_lambda)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    q = sub.add_parser('train')
    q.add_argument('--stage',choices=STAGES,default='bridge')
    q.add_argument('--agents',type=int,default=20)
    q.add_argument('--learners',type=int,default=14)
    q.add_argument('--ttl',type=int,default=12)
    q.add_argument('--seed',type=int,default=22000)
    q.add_argument('--horizon',type=int,default=600)
    q.add_argument('--rollout',type=int,default=128)
    q.add_argument('--updates',type=int,default=100)
    q.add_argument('--save-every',type=int,default=25)
    q.add_argument('--lr',type=float,default=1e-4)
    q.add_argument('--entropy',type=float,default=.02)
    q.add_argument('--beta',type=float,default=1.)
    q.add_argument('--gae-lambda',type=float,default=LAMBDA)
    q.add_argument('--warm-start',type=Path,required=True)
    q.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    if (a.agents%2 or a.learners%2 or not 2<=a.learners<=a.agents or
        min(a.ttl,a.horizon,a.rollout,a.updates,a.save_every)<1 or
        not 0<a.lr<=.01 or not 0<=a.entropy<=1 or not 0<=a.beta<=100 or not 0<=a.gae_lambda<=1):
        p.error('Invalid training settings')
    torch.set_num_threads(1)
    train(a)


if __name__=='__main__':
    main()
