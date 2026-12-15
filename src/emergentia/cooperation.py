"""Phase 7B: voluntary one-unit local gifts, without social reward shaping."""
import argparse
import copy
import csv
import hashlib
import json
from collections import Counter
from enum import Enum
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from .economy_b import fresh, write_csv
from .economy_training import economy_potential
from .four_goods import FourGoodTrainer, ALL_ORDERS, configuration
from .geography import LAYOUTS
from .model import Action, MOVEMENT, Resource, WorldConfig
from .social import SocialWorld, SocialModel, ACTIONS as OLD_ACTIONS, observations as social_obs, load_model as load_social, endpoint as social_endpoint
from .training import GAMMA

GOODS=(Resource.FOOD, Resource.WOOD)
GiftAction=Enum('GiftAction',{f'GIVE_{g.name}_{d.name}':f'give_{g.value}_{d.value}' for g in GOODS for d in MOVEMENT},type=str)
GIFTS=dict(zip(GiftAction,((g,d) for g in GOODS for d in MOVEMENT)))
ACTIONS=OLD_ACTIONS+tuple(GiftAction)
SCHEMA='cooperation-v1'
MODES=('control','gifts')
NEW_BIAS=-3.

class CooperationWorld(SocialWorld):
    def __init__(self,config,layout='regional',mode='gifts',ttl=12,trade=True,half=25,bonus=1.):
        if mode not in MODES: raise ValueError('Unknown cooperation mode')
        super().__init__(config,'market',layout,ttl,trade,half,bonus)
        self.gift_mode=mode; self.gift_events=[]; self.given=Counter(); self.received=Counter()
        self.gift_opportunity_ticks=0; self.need_opportunity_ticks=0

    def gift_targets(self,i):
        if self.gift_mode!='gifts': return {}
        x,y=self.agents[i].position
        neighbors={a.position:j for j,a in self.agents.items() if j!=i}
        return {action:neighbors[x+MOVEMENT[d][0],y+MOVEMENT[d][1]] for action,(g,d) in GIFTS.items()
                if self.agents[i].inventory[g]>0 and (x+MOVEMENT[d][0],y+MOVEMENT[d][1]) in neighbors}

    def need(self,j,g):
        # Diagnostic only. Neither feasibility nor reward depends on this flag.
        return self.agents[j].hunger>=60 if g==Resource.FOOD else self.warmth[j]<=30

    def step(self,actions):
        if set(actions)-self.agents.keys() or any(type(a) not in {type(x) for x in ACTIONS} or a not in ACTIONS for a in actions.values()):
            raise ValueError('Unknown agent or action')
        if any(self.redundant_order(i) is not None and ALL_ORDERS.get(a)==self.redundant_order(i) for i,a in actions.items()):
            raise ValueError('Redundant order must be masked')
        targets={i:self.gift_targets(i) for i in self.agents}
        planned=[]
        for i,a in sorted(actions.items()):
            if a not in GIFTS: continue
            if a not in targets[i]: raise ValueError('Infeasible gift must be masked')
            j=targets[i][a];g,_=GIFTS[a]
            planned.append(dict(tick=self.tick+1,donor=i,recipient=j,good=g.value,recipient_in_need=self.need(j,g),
                                recipient_stock_before=self.agents[j].inventory[g],donor_stock_before=self.agents[i].inventory[g]))
        self.gift_opportunity_ticks+=sum(bool(t) for t in targets.values())
        self.need_opportunity_ticks+=sum(any(self.need(j,GIFTS[a][0]) for a,j in t.items()) for t in targets.values())
        # All choices/eligibility use the same pre-action snapshot. Apply debits
        # before credits so received goods cannot finance the outgoing choice.
        for e in planned: self.agents[e['donor']].inventory[Resource(e['good'])]-=1
        for e in planned:
            self.agents[e['recipient']].inventory[Resource(e['good'])]+=1
            self.given[e['donor'],e['good']]+=1;self.received[e['recipient'],e['good']]+=1
        self.gift_events.extend(planned)
        result=super().step({i:Action.WAIT if a in GIFTS else a for i,a in actions.items()})
        for e in planned:
            i=e['donor']
            if i in self.agents: self.last_actions[i]='unknown'  # preserve 7A feature schema
        return result

    def gift_metrics(self):
        edges=Counter((e['donor'],e['recipient']) for e in self.gift_events)
        donors={i for i,j in edges}; recipients={j for i,j in edges}
        return dict(gifts=len(self.gift_events),food_gifts=sum(e['good']=='food' for e in self.gift_events),
                    wood_gifts=sum(e['good']=='wood' for e in self.gift_events),need_gifts=sum(e['recipient_in_need'] for e in self.gift_events),
                    empty_stock_gifts=sum(e['recipient_stock_before']==0 for e in self.gift_events),
                    gift_donors=len(donors),gift_recipients=len(recipients),gift_edges=len(edges),
                    repeated_gift_edges=sum(n>=2 for n in edges.values()),reciprocal_gift_pairs=sum(i<j and (j,i) in edges for i,j in edges),
                    gift_opportunity_ticks=self.gift_opportunity_ticks,need_opportunity_ticks=self.need_opportunity_ticks)

    def metrics(self): return super().metrics()|self.gift_metrics()

    def agent_rows(self):
        rows=super().agent_rows()
        for r in rows:
            i=r['agent_id']
            for g in GOODS:
                r[f'{g.value}_given']=self.given[i,g.value];r[f'{g.value}_received']=self.received[i,g.value]
        return rows

class CooperationModel(SocialModel):
    def __init__(self,base):
        nn.Module.__init__(self);self.aware=base.aware
        self.encoder,self.critic=copy.deepcopy(base.encoder),copy.deepcopy(base.critic)
        self.actor=nn.Linear(base.actor.in_features,len(ACTIONS));n=len(OLD_ACTIONS)
        with torch.no_grad():
            self.actor.weight.zero_();self.actor.bias.fill_(NEW_BIAS)
            self.actor.weight[:n].copy_(base.actor.weight);self.actor.bias[:n].copy_(base.actor.bias)

    def forward(self,x):
        n=len(ACTIONS);h=self.encoder(x[...,:-n]);return self.actor(h).masked_fill(x[...,-n:]<.5,-1e9),self.critic(h).squeeze(-1)


def observations(w,model):
    ids,x=social_obs(w,model)
    mask=x.new_zeros((len(ids),len(GIFTS)))
    for row,i in enumerate(ids):
        targets=w.gift_targets(i)
        for k,a in enumerate(GIFTS):mask[row,k]=a in targets
    return ids,torch.cat((x,mask),dim=-1)


def save_model(model,path,**metadata):
    torch.save(dict(schema=SCHEMA,actions=[a.value for a in ACTIONS],aware=model.aware,model=model.state_dict(),metadata=metadata),path)


def load_model(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    if d['schema']!=SCHEMA:return CooperationModel(load_social(path)).eval()
    if d['actions']!=[a.value for a in ACTIONS]:raise ValueError('Incompatible action schema')
    from .economy_neural import EconomyActorCritic
    from .economy_f import OrderActorCritic
    from .skills import SkillModel
    from .manufacturing import ManufacturingModel
    from .four_goods import FourGoodModel
    m=CooperationModel(SocialModel(FourGoodModel(ManufacturingModel(SkillModel(OrderActorCritic(EconomyActorCritic(),d['aware']))))))
    m.load_state_dict(d['model']);return m.eval()


def endpoint(w):
    r=social_endpoint(w)|w.gift_metrics()
    for g in GOODS:
        n=sum(e['good']==g.value for e in w.gift_events)
        if n!=sum(v for (i,k),v in w.given.items() if k==g.value) or n!=sum(v for (i,k),v in w.received.items() if k==g.value):
            raise RuntimeError('Gift conservation mismatch')
    if not 0<=r['need_gifts']<=r['gifts']<=r['gift_opportunity_ticks']<=r['agent_ticks']:raise RuntimeError('Gift exposure mismatch')
    return r


class CooperationTrainer(FourGoodTrainer):
    def __init__(self,a):
        torch.manual_seed(a.seed);self.model=load_model(a.warm_start).train();self.reference=copy.deepcopy(self.model).eval().requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=a.lr,eps=1e-5)
        self.a=a;self.horizon=a.horizon;self.entropy=a.entropy;self.beta=a.beta;self.gae_lambda=a.gae_lambda
        self.episode,self.completed,self.last_kl=0,[],0.;self.world=self.new_world()

    def new_world(self):
        a=self.a;return CooperationWorld(WorldConfig(seed=a.seed+self.episode,population=a.agents),a.layout,a.mode,a.ttl,True,a.half,a.bonus)

    @torch.no_grad()
    def collect(self,ticks):
        rows=[]
        for _ in range(ticks):
            w=self.world;ids,obs=observations(w,self.model)
            w.masked_opportunities+=sum(w.redundant_order(i) is not None for i in ids)
            logits,values=self.model(obs);dist=Categorical(logits=logits);acts=dist.sample();logp=dist.log_prob(acts)
            previous=[economy_potential(w,i) for i in ids]
            w.step({i:ACTIONS[j] for i,j in zip(ids,acts.tolist())})
            next_ids,next_obs=observations(w,self.model);boundary=not next_ids or w.tick>=self.horizon
            next_values=dict(zip(next_ids,self.model(next_obs)[1].tolist())) if next_ids else {}
            for j,i in enumerate(ids):
                alive=i in w.agents;r=(.1+GAMMA*economy_potential(w,i) if alive else -5.)-previous[j]
                if i in w.last_food_waste:r-=.02+.08*w.last_food_waste[i]/w.config.food_hunger_relief
                if i in w.last_burn_waste:r-=.02+.08*w.last_burn_waste[i]/w.economy.warmth_relief
                rows.append(dict(key=(self.episode,i),obs=obs[j],action=acts[j],logp=logp[j],value=values[j].item(),reward=r,next_value=next_values.get(i,0.),boundary=boundary or not alive))
            if boundary:
                endpoint(w);self.completed.append(w.metrics());self.episode+=1;self.world=self.new_world()
        return rows


def train(a):
    t=CooperationTrainer(a);fresh(a.out)
    cfg=configuration(a)|dict(schema=SCHEMA,reference_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest(),gift_bias=NEW_BIAS,reward='unchanged individual survival potential',gift_timing='pre-market snapshot; one unit; no payment')
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2))
    keys=('neural_survival','neural_mean_lifetime','trades','gifts','food_gifts','wood_gifts','need_gifts','gift_donors','gift_recipients','gift_opportunity_ticks')
    with (a.out/'training.csv').open('w',newline='') as f,(a.out/'episodes.jsonl').open('w') as ef:
        wr=csv.writer(f);wr.writerow(['update','samples','episodes',*['recent_'+k for k in keys],'loss','policy_loss','value_loss','entropy','reference_kl'])
        for u in range(1,a.updates+1):
            before=len(t.completed);rows=t.collect(a.rollout);loss=t.update(rows)
            for m in t.completed[before:]:ef.write(json.dumps({'update':u,**m})+'\n')
            ef.flush();recent=t.completed[-10:];av=lambda k:sum(m[k] for m in recent)/len(recent) if recent else None
            wr.writerow([u,len(rows),len(t.completed),*[av(k) for k in keys],*loss,t.last_kl]);f.flush()
            if u==1 or u%10==0 or u==a.updates:print(a.mode,u,'survival',av('neural_survival'),'gifts',av('gifts'),flush=True)
            if u%25==0 or u==a.updates:
                for name in (f'update-{u:04d}.pt','latest.pt'):save_model(t.model,a.out/name,**cfg,update=u)


@torch.no_grad()
def run_horizons(seed,horizons,agents,net,layout,mode,ttl,half,bonus):
    w=CooperationWorld(WorldConfig(seed=seed,population=agents),layout,mode,ttl,True,half,bonus)
    rng=torch.Generator().manual_seed(seed+100000)
    for h in sorted(horizons):
        while w.tick<h and w.agents:
            ids,x=observations(w,net);w.masked_opportunities+=sum(w.redundant_order(i) is not None for i in ids)
            idx=torch.multinomial(net(x)[0].softmax(-1),1,generator=rng).squeeze(-1);w.step({i:ACTIONS[j] for i,j in zip(ids,idx.tolist())})
        yield h,endpoint(w),w.agent_rows(),list(w.gift_events) if h==max(horizons) else []


def evaluate(a):
    cases=[(label,load_model(Path(p)),mode) for label,p,mode in a.case];fresh(a.out)
    (a.out/'config.json').write_text(json.dumps(configuration(a)|dict(schema=SCHEMA,gift_bias=NEW_BIAS,checkpoint_sha256={l:hashlib.sha256(Path(p).read_bytes()).hexdigest() for l,p,_ in a.case}),indent=2))
    rows=[];total=len(cases)*len(a.seeds);done=0
    with (a.out/'raw.csv').open('w',newline='') as rf,(a.out/'agents.csv').open('w',newline='') as af,(a.out/'gifts.csv').open('w',newline='') as gf:
        rw=aw=None;keys=('policy','mode','layout','horizon');gw=csv.DictWriter(gf,fieldnames=[*keys,'seed','tick','donor','recipient','good','recipient_in_need','recipient_stock_before','donor_stock_before']);gw.writeheader()
        for label,net,mode in cases:
            for seed in a.seeds:
                for h,r,people,events in run_horizons(seed,a.horizons,a.agents,net,a.layout,mode,a.ttl,a.half,a.bonus):
                    prefix=dict(policy=label,mode=mode,layout=a.layout,horizon=h,seed=seed);row=prefix|r;rows.append(row)
                    if rw is None:rw=csv.DictWriter(rf,fieldnames=list(row));rw.writeheader()
                    rw.writerow(row);rf.flush()
                    for p in people:
                        entry=prefix|p
                        if aw is None:aw=csv.DictWriter(af,fieldnames=list(entry));aw.writeheader()
                        aw.writerow(entry)
                    gw.writerows(prefix|e for e in events);gf.flush();af.flush()
                done+=1;print(f'{done}/{total} {label} {seed} survival={r["population"]} gifts={r["gifts"]}',flush=True)
    summary=[]
    for key in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        g=[r for r in rows if tuple(r[k] for k in keys)==key];s={k:sum(r[k] for r in g) for k in g[0] if k not in keys+('seed','initial_separation')}
        ratio=lambda n,d:s[n]/s[d] if s[d] else 0.
        summary.append(dict(zip(keys,key))|dict(worlds=len(g),survival=ratio('population','initial_population'),mean_lifetime=ratio('agent_ticks','initial_population'),gift_rate=ratio('gifts','gift_opportunity_ticks'),need_gift_fraction=ratio('need_gifts','gifts'),contact_fraction=ratio('contact_agent_ticks','agent_ticks'),adjacent_fraction=ratio('adjacent_agent_ticks','agent_ticks'),mean_initial_separation=sum(r['initial_separation'] for r in g)/len(g))|s)
    write_csv(a.out/'summary.csv',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True);t=sub.add_parser('train');e=sub.add_parser('evaluate')
    for q in (t,e):
        q.add_argument('--layout',choices=LAYOUTS,default='regional');q.add_argument('--agents',type=int,default=20);q.add_argument('--ttl',type=int,default=12);q.add_argument('--half',type=int,default=25);q.add_argument('--bonus',type=float,default=1.);q.add_argument('--out',type=Path,required=True)
    t.add_argument('--mode',choices=MODES,default='gifts');t.add_argument('--warm-start',type=Path,required=True)
    for k,v in [('seed',32000),('horizon',1000),('rollout',128),('updates',100)]:t.add_argument('--'+k,type=int,default=v)
    for k,v in [('lr',.0001),('entropy',.02),('beta',1.),('gae-lambda',.98)]:t.add_argument('--'+k,type=float,default=v)
    e.add_argument('--case',nargs=3,action='append',required=True,metavar=('LABEL','CHECKPOINT','MODE'));e.add_argument('--seeds',type=int,nargs='+',required=True);e.add_argument('--horizons',type=int,nargs='+',default=[1000,2000])
    a=p.parse_args();torch.set_num_threads(1)
    if a.agents<2 or a.agents%2 or min(a.ttl,a.half)<1 or not 0<=a.bonus<=2:p.error('Invalid world settings')
    if a.command=='train':
        if min(a.horizon,a.rollout,a.updates)<1 or a.seed<0 or not 0<a.lr<=.01 or not 0<=a.beta<=100 or not 0<=a.entropy<=1 or not 0<=a.gae_lambda<=1:p.error('Invalid training settings')
        train(a)
    else:
        if min(a.horizons)<1 or min(a.seeds)<0 or any(m not in MODES for _,_,m in a.case) or any(len(x)!=len(set(x)) for x in (a.seeds,a.horizons,[l for l,_,_ in a.case])):p.error('Invalid evaluation settings')
        evaluate(a)

if __name__=='__main__':main()
