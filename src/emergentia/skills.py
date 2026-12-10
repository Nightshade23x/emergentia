"""Phase 6C: matched experience observations, optional learning-by-doing yields."""
import argparse
import copy
import csv
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.distributions import Categorical

from .economy import ECON_ACTIONS, GOODS
from .economy_b import fresh, write_csv
from .economy_e import HorizonTrainer
from .economy_f import OrderActorCritic, load_order
from .economy_g import mechanism_observations, flat_row, summarise
from .economy_neural import EconomyActorCritic
from .economy_training import economy_potential
from .model import Action, Resource, WorldConfig
from .production import ProductionWorld, production_class
from .training import GAMMA

SCHEMA = 'production-skill-v1'
MODES = ('control', 'skills')
WINDOW = 200


class SkillWorld(ProductionWorld):
    def __init__(self, config, mode='control', ttl=12, trade=True, half=25, bonus=1.):
        if mode not in MODES or half <= 0 or not 0 <= bonus <= 2:
            raise ValueError('Invalid skill settings')
        super().__init__(config, 'generalist', ttl, trade)
        self.skill_mode = mode
        self.half, self.bonus = half, bonus
        self.bonus_rng = Random(config.seed + 89371)
        self.extra_harvest = Counter()
        self.window_harvest = Counter()
        self._extra_this_tick = Counter()

    def experience(self, aid, good):
        n = self.harvest[aid, good]  # actions, not output units
        return n / (n + self.half)

    def _clear(self, actions):
        # Market first, then bonus extraction before the ordinary one-unit harvest.
        # Preserve one unit for the base gather and include bonus in death inventory.
        super()._clear(actions)
        for aid, action in sorted(actions.items()):
            if action != Action.GATHER:
                continue
            agent = self.agents[aid]
            tile = self.tiles[agent.position]
            good = tile.resource
            if tile.quantity <= 0 or not self.can_gather(aid, good):
                continue
            self.window_harvest[aid, self.tick // WINDOW, good] += 1
            if self.skill_mode == 'control' or self.bonus == 0:
                continue
            expected = self.bonus * self.experience(aid, good)
            units = int(expected)
            units += int(self.bonus_rng.random() < expected - units)
            units = min(units, tile.quantity - 1)
            tile.quantity -= units
            agent.inventory[good] += units
            self.total_gathered[good] += units
            self.extra_harvest[aid, good] += units
            self._extra_this_tick[good] += units

    def step(self, actions):
        self._extra_this_tick.clear()
        result = super().step(actions)
        return replace(result, gathered={r: result.gathered[r] + self._extra_this_tick[r] for r in Resource})

    def agent_rows(self):
        rows = super().agent_rows()
        for r in rows:
            aid = r['agent_id']
            f, w = (self.harvest[aid, g] for g in GOODS)
            ef, ew = (self.extra_harvest[aid, g] for g in GOODS)
            complete = r['lived_ticks'] // WINDOW
            classes = [production_class(*(self.window_harvest[aid, j, g] for g in GOODS))
                       for j in range(complete)]
            recent = classes[-3:]
            persistent = ('insufficient' if len(recent) < 3 or 'insufficient' in recent else
                          recent[0] if len(set(recent)) == 1 and recent[0] != 'mixed' else 'not_persistent')
            r.update(food_actions=f, wood_actions=w, food_bonus=ef, wood_bonus=ew,
                     food_gathered=f+ef, wood_gathered=w+ew,
                     food_share=(f+ef)/(f+w+ef+ew) if f+w+ef+ew else None,
                     production_class=production_class(f+ef,w+ew),
                     action_class=production_class(f,w), complete_windows=complete,
                     persistent_class=persistent, window_classes=';'.join(classes))
        return rows

    def metrics(self):
        m = super().metrics()
        m.update(food_actions=sum(self.harvest[i, GOODS[0]] for i in self.initial_ids),
                 wood_actions=sum(self.harvest[i, GOODS[1]] for i in self.initial_ids),
                 food_bonus=sum(self.extra_harvest[i, GOODS[0]] for i in self.initial_ids),
                 wood_bonus=sum(self.extra_harvest[i, GOODS[1]] for i in self.initial_ids))
        return m


class SkillModel(OrderActorCritic):
    def __init__(self, base):
        nn.Module.__init__(self)
        self.aware = base.aware
        self.encoder = copy.deepcopy(base.encoder)
        self.actor = copy.deepcopy(base.actor)
        self.critic = copy.deepcopy(base.critic)
        old = self.encoder[0]
        new = nn.Linear(old.in_features+2, old.out_features)
        with torch.no_grad():
            new.weight.zero_(); new.weight[:, :-2].copy_(old.weight); new.bias.copy_(old.bias)
        self.encoder[0] = new

    def forward(self, x):
        n = len(ECON_ACTIONS)
        h = self.encoder(x[..., :-n])
        return self.actor(h).masked_fill(x[..., -n:] < .5, -1e9), self.critic(h).squeeze(-1)


def observations(w, model):
    ids, obs = mechanism_observations(w, model)
    if isinstance(model, SkillModel):
        n = len(ECON_ACTIONS)
        e = obs.new_tensor([[w.experience(i,g) for g in GOODS] for i in ids]).reshape(len(ids),2)
        obs = torch.cat((obs[:, :-n], e, obs[:, -n:]), dim=-1)
    return ids, obs


def load_model(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data['schema'] != SCHEMA:
        return load_order(path)
    if data['actions'] != [a.value for a in ECON_ACTIONS]:
        raise ValueError('Incompatible actions')
    model = SkillModel(OrderActorCritic(EconomyActorCritic(), data['aware']))
    model.load_state_dict(data['model'])
    return model.eval()


def save_model(model, path, **metadata):
    torch.save(dict(schema=SCHEMA, actions=[a.value for a in ECON_ACTIONS], aware=model.aware,
                    model=model.state_dict(), metadata=metadata), path)


class SkillTrainer(HorizonTrainer):
    def __init__(self, a):
        torch.manual_seed(a.seed)
        base = load_model(a.warm_start)
        if not isinstance(base, OrderActorCritic):
            raise ValueError('Requires order-aware checkpoint')
        self.model = (base if isinstance(base,SkillModel) else SkillModel(base)).train()
        self.reference = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=a.lr, eps=1e-5)
        self.entropy, self.beta, self.gae_lambda = a.entropy,a.beta,a.gae_lambda
        self.a = a
        self.horizon = a.horizon
        self.episode, self.completed, self.last_kl = 0, [], 0.
        self.world = self.new_world()

    def new_world(self):
        a = self.a
        return SkillWorld(WorldConfig(seed=a.seed+self.episode,population=a.agents),a.mode,a.ttl,True,a.half,a.bonus)

    @torch.no_grad()
    def collect(self,ticks):
        rows=[]
        for _ in range(ticks):
            w=self.world
            ids,obs=observations(w,self.model)
            w.masked_opportunities += sum(w.redundant_order(i) is not None for i in ids)
            logits,values=self.model(obs)
            dist=Categorical(logits=logits); actions=dist.sample(); logp=dist.log_prob(actions)
            previous=[economy_potential(w,i) for i in ids]
            w.step({i:ECON_ACTIONS[j] for i,j in zip(ids,actions.tolist())})
            next_ids,next_obs=observations(w,self.model)
            boundary=not next_ids or w.tick>=self.horizon
            next_by_id=dict(zip(next_ids,self.model(next_obs)[1].tolist())) if next_ids else {}
            for j,aid in enumerate(ids):
                alive=aid in w.agents
                r=(.1+GAMMA*economy_potential(w,aid) if alive else -5.)-previous[j]
                if aid in w.last_food_waste: r-=.02+.08*w.last_food_waste[aid]/w.config.food_hunger_relief
                if aid in w.last_burn_waste: r-=.02+.08*w.last_burn_waste[aid]/w.economy.warmth_relief
                rows.append(dict(key=(self.episode,aid),obs=obs[j],action=actions[j],logp=logp[j],value=values[j].item(),reward=r,next_value=next_by_id.get(aid,0.),boundary=boundary or not alive))
            if boundary:
                self.completed.append(w.metrics()); self.episode+=1; self.world=self.new_world()
        return rows


def config(a):
    return {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}


def train(a):
    t=SkillTrainer(a); fresh(a.out)
    cfg={**config(a),'reference_sha256':hashlib.sha256(a.warm_start.read_bytes()).hexdigest(),'window':WINDOW,'torch_version':str(torch.__version__)}
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2))
    keys=('neural_survival','neural_mean_lifetime','trades','food_actions','wood_actions','food_bonus','wood_bonus','cold_deaths')
    with (a.out/'training.csv').open('w',newline='') as f, (a.out/'episodes.jsonl').open('w') as ef:
        wr=csv.writer(f); wr.writerow(['update','samples','episodes',*['recent_'+k for k in keys],'loss','policy_loss','value_loss','entropy','reference_kl'])
        for u in range(1,a.updates+1):
            before=len(t.completed); rows=t.collect(a.rollout); loss=t.update(rows)
            for m in t.completed[before:]:
                ef.write(json.dumps({'update':u,**{k:v for k,v in m.items() if k not in ('role_actions','learner_actions','neural_food_survivors','neural_wood_survivors')}})+'\n')
            ef.flush(); recent=t.completed[-10:]
            record=[u,len(rows),len(t.completed),*[sum(m[k] for m in recent)/len(recent) if recent else None for k in keys],*loss,t.last_kl]
            wr.writerow(record); f.flush()
            if u==1 or u%10==0 or u==a.updates: print(a.mode,u,record[3:11],flush=True)
            if u%a.save_every==0 or u==a.updates:
                for name in (f'update-{u:04d}.pt','latest.pt'): save_model(t.model,a.out/name,**cfg,update=u)


def run_horizons(seed,horizons,agents,model,mode,ttl,trade,half,bonus):
    w=SkillWorld(WorldConfig(seed=seed,population=agents),mode,ttl,trade,half,bonus)
    rng=torch.Generator().manual_seed(seed+100000)
    for h in sorted(horizons):
        while w.tick<h and w.agents:
            with torch.no_grad():
                ids,obs=observations(w,model)
                w.masked_opportunities+=sum(w.redundant_order(i) is not None for i in ids)
                idx=torch.multinomial(model(obs)[0].softmax(-1),1,generator=rng).squeeze(-1)
            w.step({i:ECON_ACTIONS[j] for i,j in zip(ids,idx.tolist())})
        yield h,w.metrics(),w.agent_rows()


def evaluate(a):
    cases=[(label,load_model(Path(path)),mode) for label,path,mode in a.case]
    cfg={**config(a),'checkpoint_sha256':{label:hashlib.sha256(Path(path).read_bytes()).hexdigest() for label,path,_ in a.case},'window':WINDOW}
    fresh(a.out); (a.out/'config.json').write_text(json.dumps(cfg,indent=2))
    rows=[]
    with (a.out/'raw.csv').open('w',newline='') as raw,(a.out/'agents.csv').open('w',newline='') as af:
        rw=aw=None
        for label,model,mode in cases:
            for trade in ([True,False] if a.ablate else [True]):
                for seed in a.seeds:
                    for h,m,people in run_horizons(seed,a.horizons,a.agents,model,mode,a.ttl,trade,a.half,a.bonus):
                        prefix=dict(policy=label,condition=mode,trade_enabled=trade,seed=seed,horizon=h)
                        row=flat_row(prefix,m); row['neural_food_survivors']=row['neural_wood_survivors']=0
                        for k in ('food_actions','wood_actions','food_bonus','wood_bonus'): row[k]=m[k]
                        for cohort,group in [('all',people),('alive',[p for p in people if p['alive']])]:
                            for kind in ('production_class','action_class','persistent_class'):
                                for cls in ('food_focused','wood_focused','mixed','insufficient','not_persistent'):
                                    row[f'{cohort}_{kind}_{cls}']=sum(p[kind]==cls for p in group)
                        rows.append(row)
                        published={**row,'neural_food_survivors':None,'neural_wood_survivors':None}
                        if rw is None: rw=csv.DictWriter(raw,fieldnames=list(published)); rw.writeheader()
                        rw.writerow(published); raw.flush()
                        for p in people:
                            entry={**prefix,**p}
                            if aw is None: aw=csv.DictWriter(af,fieldnames=list(entry)); aw.writeheader()
                            aw.writerow(entry)
                        af.flush(); print(label,mode,trade,seed,h,m['population'],flush=True)
    summary=summarise(rows)
    for s in summary:
        s['food_producer_survival']=s['wood_producer_survival']=None
        group=[r for r in rows if all(r[k]==s[k] for k in ('policy','condition','trade_enabled','horizon'))]
        for k in group[0]:
            if k.startswith(('all_','alive_')) or k in ('food_actions','wood_actions','food_bonus','wood_bonus'):
                s[k]=sum(r[k] for r in group)
        for kind in ('production_class','action_class','persistent_class'):
            n=s['survivors']-s[f'alive_{kind}_insufficient']
            s[f'alive_{kind}_focused_fraction']=(s[f'alive_{kind}_food_focused']+s[f'alive_{kind}_wood_focused'])/n if n else None
    write_csv(a.out/'summary.csv',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train'); e=sub.add_parser('evaluate')
    for q in (t,e):
        q.add_argument('--agents',type=int,default=20); q.add_argument('--ttl',type=int,default=12)
        q.add_argument('--half',type=int,default=25); q.add_argument('--bonus',type=float,default=1.)
        q.add_argument('--out',type=Path,required=True)
    t.add_argument('--mode',choices=MODES,required=True); t.add_argument('--warm-start',type=Path,required=True)
    for k,v in [('seed',27000),('horizon',1000),('rollout',128),('updates',100),('save-every',25)]: t.add_argument('--'+k,type=int,default=v)
    for k,v in [('lr',.0001),('entropy',.02),('beta',1.),('gae-lambda',.98)]: t.add_argument('--'+k,type=float,default=v)
    e.add_argument('--case',nargs=3,action='append',required=True,metavar=('LABEL','CHECKPOINT','MODE'))
    e.add_argument('--seeds',type=int,nargs='+',required=True); e.add_argument('--horizons',type=int,nargs='+',default=[600,1000,2000]); e.add_argument('--ablate',action='store_true')
    a=p.parse_args(); torch.set_num_threads(1)
    if a.agents<2 or a.agents%2 or min(a.ttl,a.half)<1 or not 0<=a.bonus<=2: p.error('Invalid world settings')
    if a.command=='train':
        if min(a.horizon,a.rollout,a.updates,a.save_every)<1 or not 0<a.lr<=.01 or not 0<=a.beta<=100 or not 0<=a.entropy<=1 or not 0<=a.gae_lambda<=1: p.error('Invalid training settings')
        train(a)
    else:
        if min(a.horizons)<1 or any(mode not in MODES for _,_,mode in a.case) or any(len(x)!=len(set(x)) for x in (a.seeds,a.horizons,[label for label,_,_ in a.case])): p.error('Invalid evaluation settings')
        evaluate(a)

if __name__=='__main__': main()
