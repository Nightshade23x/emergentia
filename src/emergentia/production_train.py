"""Phase 6B: train and compare unrestricted two-good neural economies."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from .economy_b import fresh, write_csv
from .economy_f import load_order, save_order
from .economy_g import flat_row
from .economy_g_train import MechanismTrainer
from .model import WorldConfig
from .production import CLASSES, MODES, ProductionWorld, production_summary, run_horizons
from .training import GAMMA


class GeneralistTrainer(MechanismTrainer):
    """Use exactly the Phase 5G rollout, reward, masks and PPO update."""
    def __init__(self, seed, horizon, agents, warm_start, ttl, entropy, lr, beta, gae_lambda):
        super().__init__(seed, horizon, agents, warm_start, 'target', ttl, entropy,
                         lr, beta, gae_lambda, 'dedupe')

    def new_world(self):
        return ProductionWorld(WorldConfig(seed=self.seed+self.episode,
                               population=self.agents), 'generalist', self.ttl, True)


def train(a):
    if not a.warm_start.is_file():
        raise SystemExit(f'Missing checkpoint: {a.warm_start}')
    digest = hashlib.sha256(a.warm_start.read_bytes()).hexdigest()
    t = GeneralistTrainer(a.seed, a.horizon, a.agents, a.warm_start, a.ttl,
                          a.entropy, a.lr, a.beta, a.gae_lambda)
    fresh(a.out)
    cfg = {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}
    cfg.update(mode='generalist', condition='dedupe', reserve=0, skills=False,
               all_neural=True, reference_sha256=digest, gamma=GAMMA,
               kl_direction='reference||policy', torch_version=str(torch.__version__))
    (a.out/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    with (a.out/'training.csv').open('w', newline='', encoding='utf-8') as f, \
         (a.out/'episodes.jsonl').open('w', encoding='utf-8') as ef:
        wr = csv.writer(f)
        wr.writerow(['update','samples','episodes','recent_survival','recent_mean_lifetime',
                     'recent_trades','recent_food_gathered','recent_wood_gathered',
                     'recent_cold_deaths','recent_estate_coins','recent_identical_resubmissions',
                     'loss','policy_loss','value_loss','entropy','reference_kl'])
        for u in range(1, a.updates+1):
            before = len(t.completed)
            rows = t.collect(a.rollout)
            loss = t.update(rows)
            for m in t.completed[before:]:
                # Random internal cohort labels are not real professions.
                published = {k:v for k,v in m.items() if k not in
                             ('neural_food_survivors','neural_wood_survivors','role_actions','learner_actions')}
                ef.write(json.dumps({'update':u, **published})+'\n')
            ef.flush()
            recent = t.completed[-10:]
            av = lambda fn: sum(fn(m) for m in recent)/len(recent) if recent else None
            record = [u,len(rows),len(t.completed),av(lambda m:m['neural_survival']),
                      av(lambda m:m['neural_mean_lifetime']),av(lambda m:m['trades']),
                      av(lambda m:m['total_gathered']['food']),av(lambda m:m['total_gathered']['wood']),
                      av(lambda m:m['cold_deaths']),av(lambda m:m['estate_coins']),
                      av(lambda m:m['identical_resubmissions']),*loss,t.last_kl]
            wr.writerow(record); f.flush()
            if u==1 or u%10==0 or u==a.updates:
                print(f'{u}/{a.updates} | survival={record[3]} | lifetime={record[4]} | '
                      f'trades={record[5]} | KL={t.last_kl:.5f}', flush=True)
            if u%a.save_every==0 or u==a.updates:
                for name in (f'update-{u:04d}.pt','latest.pt'):
                    save_order(t.model, a.out/name, update=u, stage='target', mode='generalist',
                               skills=False, seed=a.seed, learners=a.agents, ttl=a.ttl,
                               condition='dedupe', horizon=a.horizon, beta=a.beta,
                               gamma=GAMMA, gae_lambda=a.gae_lambda, reference_sha256=digest)


def evaluate(a):
    models = []
    for label, path in a.checkpoint:
        path = Path(path)
        if not path.is_file():
            raise SystemExit(f'Missing checkpoint: {path}')
        models.append((label, load_order(path), hashlib.sha256(path.read_bytes()).hexdigest()))
    fresh(a.out)
    cfg = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    cfg.update(checkpoint_sha256={label:digest for label,_,digest in models},
               condition='dedupe', reserve=0, skills=False, frozen_policy=True,
               classification_min_harvest=10, classification_focus_share=.8,
               torch_version=str(torch.__version__))
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    rows = []
    with (a.out/'raw.csv').open('w',newline='',encoding='utf-8') as raw, \
         (a.out/'agents.csv').open('w',newline='',encoding='utf-8') as agents:
        rw = aw = None
        for label,model,_ in models:
            for mode in a.modes:
                for trade in ([True,False] if a.ablate else [True]):
                    for seed in a.seeds:
                        for h,m,people in run_horizons(seed,a.horizons,a.agents,model,mode,a.ttl,trade):
                            prefix = dict(policy=label,condition=mode,trade_enabled=trade,seed=seed,horizon=h)
                            row = flat_row(prefix,m)
                            if mode=='generalist':
                                row['neural_food_survivors']=row['neural_wood_survivors']=0
                            for cls in CLASSES:
                                row[f'all_{cls}']=sum(r['production_class']==cls for r in people)
                                row[f'alive_{cls}']=sum(r['alive'] and r['production_class']==cls for r in people)
                            rows.append(row)
                            published=dict(row)
                            if mode=='generalist':
                                published['neural_food_survivors']=published['neural_wood_survivors']=None
                            if rw is None:
                                rw=csv.DictWriter(raw,fieldnames=list(published)); rw.writeheader()
                            rw.writerow(published); raw.flush()
                            for person in people:
                                entry={**prefix,**person}
                                if aw is None:
                                    aw=csv.DictWriter(agents,fieldnames=list(entry)); aw.writeheader()
                                aw.writerow(entry)
                            agents.flush()
                            print(label,mode,trade,seed,h,m['population'],m['trades'],flush=True)
    write_csv(a.out/'summary.csv',production_summary(rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train')
    t.add_argument('--seed',type=int,default=26000)
    t.add_argument('--horizon',type=int,default=1000)
    t.add_argument('--rollout',type=int,default=128)
    t.add_argument('--updates',type=int,default=100)
    t.add_argument('--save-every',type=int,default=25)
    t.add_argument('--lr',type=float,default=1e-4)
    t.add_argument('--entropy',type=float,default=.02)
    t.add_argument('--beta',type=float,default=1.)
    t.add_argument('--gae-lambda',type=float,default=.98)
    t.add_argument('--warm-start',type=Path,required=True)
    e=sub.add_parser('evaluate')
    e.add_argument('--checkpoint',nargs=2,action='append',required=True,metavar=('LABEL','PATH'))
    e.add_argument('--modes',nargs='+',choices=MODES,default=['generalist'])
    e.add_argument('--horizons',type=int,nargs='+',default=[600,1000,2000])
    e.add_argument('--seeds',type=int,nargs='+',required=True)
    e.add_argument('--ablate',action='store_true')
    for q in (t,e):
        q.add_argument('--agents',type=int,default=20)
        q.add_argument('--ttl',type=int,default=12)
        q.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.agents<2 or a.agents%2 or a.ttl<1:
        p.error('Positive TTL and even population >=2 required')
    if a.command=='train':
        if (min(a.horizon,a.rollout,a.updates,a.save_every)<1 or not 0<a.lr<=.01
            or not 0<=a.entropy<=1 or not 0<=a.beta<=100 or not 0<=a.gae_lambda<=1):
            p.error('Invalid training settings')
    else:
        if min(a.horizons)<1 or any(len(x)!=len(set(x)) for x in
                (a.horizons,a.seeds,a.modes,[label for label,_ in a.checkpoint])):
            p.error('Positive horizons and unique modes, seeds, horizons and labels required')
    torch.set_num_threads(1)
    if a.command=='train': train(a)
    else: evaluate(a)


if __name__=='__main__':
    main()
